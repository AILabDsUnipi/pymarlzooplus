from __future__ import annotations

import copy
import itertools
import warnings
from collections import Counter, defaultdict
from contextvars import ContextVar
from functools import cached_property, reduce
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    NoReturn,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

import numpy as np

from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.actions import (
    Action,
    Direction,
)
from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.utils import (
    classproperty,
    pos_distance,
    read_layout_dict,
)

if TYPE_CHECKING:
    from numpy import ndarray

    from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.planning.planners import (
        MediumLevelActionManager,
        MotionPlanner,
    )


class _RecipeBook:
    """Own one layout's ingredient limit, order economics and recipe cache.

    Args:
        conf: Recipe settings copied from the owning grid. The cache contains
            canonical ingredient tuples and is never reused across configurations.
    """

    def __init__(self, conf: Dict[str, Any]) -> None:
        """Validate and retain independent cooking and reward settings.

        Args:
            conf: Optional per-order, per-ingredient or fixed rewards and times.

        Raises:
            ValueError: Invalid capacity or conflicting reward and time definitions.
        """
        self.config = copy.deepcopy(conf)
        self.limit: int = conf.get("max_num_ingredients", conf.get("num_items_for_soup", 3))
        if not isinstance(self.limit, int) or self.limit < 1:
            raise ValueError("Soup capacity must be a positive integer")
        self.cache: Dict[Tuple[str, ...], Recipe] = {}
        self._cook_time = None
        self._delivery_reward = None
        self._value_mapping = None
        self._time_mapping = None
        self._onion_value = None
        self._onion_time = None
        self._tomato_value = None
        self._tomato_time = None

        ## Basic checks for validity ##

        # Mutual Exclusion
        if (
            "tomato_time" in conf
            and not "onion_time" in conf
            or "onion_time" in conf
            and not "tomato_time" in conf
        ):
            raise ValueError("Must specify both 'onion_time' and 'tomato_time'")
        if (
            "tomato_value" in conf
            and not "onion_value" in conf
            or "onion_value" in conf
            and not "tomato_value" in conf
        ):
            raise ValueError("Must specify both 'onion_value' and 'tomato_value'")
        if "tomato_value" in conf and "delivery_reward" in conf:
            raise ValueError("'delivery_reward' incompatible with '<ingredient>_value'")
        if "tomato_value" in conf and "recipe_values" in conf:
            raise ValueError("'recipe_values' incompatible with '<ingredient>_value'")
        if "recipe_values" in conf and "delivery_reward" in conf:
            raise ValueError("'delivery_reward' incompatible with 'recipe_values'")
        if "tomato_time" in conf and "cook_time" in conf:
            raise ValueError("'cook_time' incompatible with '<ingredient>_time")
        if "tomato_time" in conf and "recipe_times" in conf:
            raise ValueError("'recipe_times' incompatible with '<ingredient>_time'")
        if "recipe_times" in conf and "cook_time" in conf:
            raise ValueError("'delivery_reward' incompatible with 'recipe_times'")

        # recipe_ lists and orders compatibility
        if "recipe_values" in conf:
            if not "all_orders" in conf or not conf["all_orders"]:
                raise ValueError("Must specify 'all_orders' if 'recipe_values' specified")
            if not len(conf["all_orders"]) == len(conf["recipe_values"]):
                raise ValueError(
                    "Number of recipes in 'all_orders' must be the same as number in 'recipe_values"
                )
        if "recipe_times" in conf:
            if not "all_orders" in conf or not conf["all_orders"]:
                raise ValueError("Must specify 'all_orders' if 'recipe_times' specified")
            if not len(conf["all_orders"]) == len(conf["recipe_times"]):
                raise ValueError(
                    "Number of recipes in 'all_orders' must be the same as number in 'recipe_times"
                )

        ## Configure ##

        if "cook_time" in conf:
            self._cook_time = conf["cook_time"]

        if "delivery_reward" in conf:
            self._delivery_reward = conf["delivery_reward"]

        if "recipe_values" in conf:
            self._value_mapping = {
                tuple(sorted(recipe["ingredients"])): value
                for (recipe, value) in zip(conf["all_orders"], conf["recipe_values"])
            }

        if "recipe_times" in conf:
            self._time_mapping = {
                tuple(sorted(recipe["ingredients"])): time
                for (recipe, time) in zip(conf["all_orders"], conf["recipe_times"])
            }

        if "tomato_time" in conf:
            self._tomato_time = conf["tomato_time"]

        if "onion_time" in conf:
            self._onion_time = conf["onion_time"]

        if "tomato_value" in conf:
            self._tomato_value = conf["tomato_value"]

        if "onion_value" in conf:
            self._onion_value = conf["onion_value"]

    def all_recipes(self) -> Set[Recipe]:
        """Enumerate exactly the nonempty multisets allowed by this layout.

        Returns:
            Set[Recipe]: Canonical objects sharing this book's settings.
        """
        return {
            Recipe(items, self)
            for size in range(1, self.limit + 1)
            for items in itertools.combinations_with_replacement(Recipe.ALL_INGREDIENTS, size)
        }

    def __reduce__(self) -> Tuple[type, Tuple[Dict[str, Any]]]:
        """Reconstruct settings without serializing the cyclic recipe cache.

        Returns:
            Tuple: Book constructor and its independent configuration.
        """
        return type(self), (self.config,)


# Standalone factory calls can use the current context's defaults. Grids, states,
# soups and recipes always retain their own book, even after another grid is created.
_default_recipes = ContextVar("overcooked_recipes", default=_RecipeBook({}))


class Recipe:
    """Canonical ingredient multiset bound to its originating recipe book.

    Args:
        ingredients: Ingredient names including duplicates.
        book: Layout-specific cooking and delivery settings.
    """

    @classproperty
    def MAX_NUM_INGREDIENTS(cls) -> int:
        """Look up the standalone factory capacity.

        Returns:
            int: Maximum ingredients in the calling context.
        """
        return _default_recipes.get().limit

    TOMATO = "tomato"
    ONION = "onion"
    ALL_INGREDIENTS = [ONION, TOMATO]

    STR_REP = {"tomato": "†", "onion": "ø"}

    def __new__(
        cls,
        ingredients: Sequence[str],
        book: Optional[_RecipeBook] = None,
    ) -> Recipe:
        """Intern a valid multiset only within its own layout.

        Args:
            ingredients: Nonempty sequence of ingredient names.
            book: Owning layout or the standalone factory default.

        Returns:
            Recipe: Canonical recipe for this configuration.

        Raises:
            ValueError: Unknown ingredients, empty recipe or overfull soup.
        """
        book = book or _default_recipes.get()
        if not ingredients or not hasattr(ingredients, "__iter__") or len(ingredients) == 0:
            raise ValueError(
                "Invalid input recipe. Must be ingredients iterable with non-zero length"
            )
        for elem in ingredients:
            if not elem in cls.ALL_INGREDIENTS:
                raise ValueError(
                    "Invalid ingredient: {0}. Recipe can only contain ingredients {1}".format(
                        elem, cls.ALL_INGREDIENTS
                    )
                )
        if len(ingredients) > book.limit:
            raise ValueError(f"Recipe can contain at most {book.limit} ingredients")
        key = tuple(sorted(ingredients))
        if key not in book.cache:
            recipe = super().__new__(cls)
            recipe._book = book
            recipe._ingredients = key
            book.cache[key] = recipe
        return book.cache[key]

    def __getnewargs__(self) -> Tuple[Sequence[str], _RecipeBook]:
        """Preserve the recipe's owner during pickle reconstruction.

        Returns:
            Tuple: Canonical ingredient names and the grid's recipe book.
        """
        return self._ingredients, self._book

    def __int__(self) -> int:
        """Encode ingredient counts into a sortable integer, with a separate range for mixed
        recipes.

        Returns:
            int: Encode ingredient counts into a sortable integer, with a separate range for
                mixed recipes.
        """
        num_tomatoes = len([_ for _ in self.ingredients if _ == Recipe.TOMATO])
        num_onions = len([_ for _ in self.ingredients if _ == Recipe.ONION])

        mixed_mask = int(bool(num_tomatoes * num_onions))
        mixed_shift = (self._book.limit + 1) ** len(Recipe.ALL_INGREDIENTS)
        encoding = num_onions + (self._book.limit + 1) * num_tomatoes

        return mixed_mask * encoding * mixed_shift + encoding

    def __hash__(self) -> int:
        """Hash the sorted ingredient tuple.

        Returns:
            int: Hash the sorted ingredient tuple.
        """
        return hash(self.ingredients)

    def __eq__(self, other: object) -> bool:
        """Compare recipes by their sorted ingredient tuples.

        Args:
            other: Candidate recipe or unrelated object.

        Returns:
            True for recipes with identical ingredient names and counts.
        """
        return isinstance(other, Recipe) and self.ingredients == other.ingredients

    def __ne__(self, other: object) -> bool:
        """Return the negation of recipe equality.

        Args:
            other: Candidate recipe or unrelated object.

        Returns:
            True when the candidate is unrelated or uses different ingredients.
        """
        return not self.__eq__(other)

    def __lt__(self, other: Recipe) -> bool:
        """Compare recipes by their integer ordering code.

        Args:
            other (Recipe): Other instance whose stored state is compared with this instance.

        Returns:
            bool: Compare recipes by their integer ordering code.
        """
        return int(self) < int(other)

    def __le__(self, other: Recipe) -> bool:
        """Compare integer ordering codes using less-than-or-equal.

        Args:
            other (Recipe): Other instance whose stored state is compared with this instance.

        Returns:
            bool: Compare integer ordering codes using less-than-or-equal.
        """
        return int(self) <= int(other)

    def __gt__(self, other: Recipe) -> bool:
        """Compare recipes by their integer ordering code.

        Args:
            other (Recipe): Other instance whose stored state is compared with this instance.

        Returns:
            bool: Compare recipes by their integer ordering code.
        """
        return int(self) > int(other)

    def __ge__(self, other: Recipe) -> bool:
        """Compare integer ordering codes using greater-than-or-equal.

        Args:
            other (Recipe): Other instance whose stored state is compared with this instance.

        Returns:
            bool: Compare integer ordering codes using greater-than-or-equal.
        """
        return int(self) >= int(other)

    def __repr__(self) -> str:
        """Represent the recipe as its sorted ingredient tuple.

        Returns:
            str: Represent the recipe as its sorted ingredient tuple.
        """
        return self.ingredients.__repr__()

    def __iter__(self) -> Iterator[str]:
        """Iterate through ingredients in canonical sorted order.

        Returns:
            Iterator[str]: Iterate through ingredients in canonical sorted order.
        """
        return iter(self.ingredients)

    def __copy__(self) -> Recipe:
        """Request the canonical recipe instance for the same ingredients.

        Returns:
            Recipe: Reconstructed, loaded, or copied Recipe instance with the fields described
                above.
        """
        return self

    def __deepcopy__(self, memo: Dict[int, Any]) -> Recipe:
        """Copy the ingredient representation and resolve its canonical recipe instance.

        Args:
            memo (Dict[int, Any]): Object-identity memo used by Python deepcopy to preserve
                shared references. Accepted for interface compatibility; this implementation
                does not read it directly.

        Returns:
            Recipe: Reconstructed, loaded, or copied Recipe instance with the fields described
                above.
        """
        return self

    @property
    def ingredients(self) -> Tuple[str, ...]:
        """Return the sorted immutable tuple of ingredient names.

        Returns:
            Tuple[str, ...]: Ingredient names, including multiplicity; recipes use a canonical
                sorted tuple.
        """
        return tuple(sorted(self._ingredients))

    @ingredients.setter
    def ingredients(self, _: Any) -> NoReturn:
        """Reject attempts to replace ingredients after recipe construction.

        Args:
            _ (Any): Assigned value rejected by this read-only recipe property. Accepted for
                interface compatibility; this implementation does not read it directly.

        Returns:
            NoReturn: This implementation raises; subclasses or callers must provide the
                supported operation.
        """
        raise AttributeError(
            "Recpes are read-only. Do not modify instance attributes after creation"
        )

    @property
    def value(self) -> float:
        """Resolve delivery value from fixed, per-recipe, or ingredient-specific settings, then the
        default.

        Returns:
            float: Recipe delivery value or potential score after the configured bonuses and
                discounts.
        """
        # A zero reward is a configured payoff. Only None means unspecified.
        if self._book._delivery_reward is not None:
            return self._book._delivery_reward
        if self._book._value_mapping and self.ingredients in self._book._value_mapping:
            return self._book._value_mapping[self.ingredients]
        if self._book._onion_value is not None and self._book._tomato_value is not None:
            num_onions = len(
                [ingredient for ingredient in self.ingredients if ingredient == self.ONION]
            )
            num_tomatoes = len(
                [ingredient for ingredient in self.ingredients if ingredient == self.TOMATO]
            )
            return self._book._tomato_value * num_tomatoes + self._book._onion_value * num_onions
        return 20

    @property
    def time(self) -> int:
        """Resolve cooking time from fixed, per-recipe, or ingredient-specific settings, then the
        default.

        Returns:
            int: Cooking duration or remaining cooking ticks for the current recipe.
        """
        # Zero cooking ticks makes a soup ready as soon as cooking starts.
        if self._book._cook_time is not None:
            return self._book._cook_time
        if self._book._time_mapping and self.ingredients in self._book._time_mapping:
            return self._book._time_mapping[self.ingredients]
        if self._book._onion_time is not None and self._book._tomato_time is not None:
            num_onions = len(
                [ingredient for ingredient in self.ingredients if ingredient == self.ONION]
            )
            num_tomatoes = len(
                [ingredient for ingredient in self.ingredients if ingredient == self.TOMATO]
            )
            return self._book._onion_time * num_onions + self._book._tomato_time * num_tomatoes
        return 20

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the canonical ingredient tuple.

        Returns:
            Dict[str, Any]: Serialize the canonical ingredient tuple.
        """
        return {"ingredients": self.ingredients}

    def neighbors(self) -> List[Recipe]:
        """Return all "neighbor" recipes to this recipe. A neighbor recipe is one that can be obtained
        by adding exactly one ingredient to the current recipe

        Returns:
            List[Recipe]: Recipes obtained by adding one permitted ingredient without exceeding
                the ingredient limit.
        """
        neighbors = []
        if len(self.ingredients) == self._book.limit:
            return neighbors
        for ingredient in self.ALL_INGREDIENTS:
            new_ingredients = [*self.ingredients, ingredient]
            new_recipe = Recipe(new_ingredients, self._book)
            neighbors.append(new_recipe)
        return neighbors

    @classproperty
    def ALL_RECIPES(cls) -> Set[Recipe]:
        """Lazily enumerate supported recipes and return the cached recipe instances as a set.

        Returns:
            Set[Recipe]: Cached set of all recipes permitted by the active recipe configuration.
        """
        return _default_recipes.get().all_recipes()

    @classproperty
    def configuration(cls) -> Dict[str, Any]:
        """Read standalone recipe settings without exposing mutable internal state.

        Returns:
            Dict: Independent copy of the current context's recipe configuration.
        """
        return copy.deepcopy(_default_recipes.get().config)

    @classmethod
    def configure(cls, conf: Dict[str, Any]) -> None:
        """Set defaults for standalone recipe factories in the calling context.

        Args:
            conf: Ingredient capacity and compatible reward and cooking options.

        Returns:
            None: Existing grids and their recipes retain their settings.
        """
        _default_recipes.set(_RecipeBook(conf))

    @classmethod
    def generate_random_recipes(
        cls,
        n: int = 1,
        min_size: int = 2,
        max_size: int = 3,
        ingredients: Optional[Sequence[str]] = None,
        recipes: Optional[Sequence[Recipe]] = None,
        unique: bool = True,
    ) -> ndarray:
        """n (int): how many recipes generate
        min_size (int): min generated recipe size
        max_size (int): max generated recipe size
        ingredients (list(str)): list of ingredients used for generating recipes (default is cls.ALL_INGREDIENTS)
        recipes (list(Recipe)): list of recipes to choose from (default is cls.ALL_RECIPES)
        unique (bool): if all recipes are unique (without repeats)

        Args:
            n (int): Number of recipes or samples requested from this operation. Defaults to
                ``1``.
            min_size (int): Minimum collection size or maximum rendered width allowed by the
                operation. Defaults to ``2``.
            max_size (int): Number of samples, storage slots, or steps used by the containing
                operation. Defaults to ``3``.
            ingredients (Optional[Sequence[str]]): Ingredient names forming the recipe or soup,
                with repeated names representing multiple ingredients. Defaults to ``None``.
            recipes (Optional[Sequence[Recipe]]): Candidate ingredient multisets used for recipe
                selection or enumeration. Defaults to ``None``.
            unique (bool): Whether repeated sampled recipes or generated entries are removed.
                Defaults to ``True``.

        Returns:
            ndarray: n (int): how many recipes generate min_size (int): min generated recipe
                size max_size (int): max generated recipe size ingredients (list(str)): list of
                ingredients used for generating recipes (default is cls.ALL_INGREDIENTS) recipes
                (list(Recipe)): list of recipes to choose from (default is cls.ALL_RECIPES)
                unique (bool): if all recipes are unique (without repeats)
        """
        if recipes is None:
            recipes = cls.ALL_RECIPES

        ingredients = set(ingredients or cls.ALL_INGREDIENTS)
        choice_replace = not unique

        assert 1 <= min_size <= max_size <= cls.MAX_NUM_INGREDIENTS
        assert all(ingredient in cls.ALL_INGREDIENTS for ingredient in ingredients)

        def valid_size(r: Recipe) -> bool:
            """Check whether a candidate recipe satisfies the requested ingredient-count interval.

            Args:
                r (Recipe): Candidate recipe tested against the allowed size or ingredient set.

            Returns:
                bool: Check whether a candidate recipe satisfies the requested ingredient-count
                    interval.
            """
            return min_size <= len(r.ingredients) <= max_size

        def valid_ingredients(r: Recipe) -> bool:
            """Check whether every candidate ingredient is in the permitted set.

            Args:
                r (Recipe): Candidate recipe tested against the allowed size or ingredient set.

            Returns:
                bool: Check whether every candidate ingredient is in the permitted set.
            """
            return all(i in ingredients for i in r.ingredients)

        relevant_recipes = [r for r in recipes if valid_size(r) and valid_ingredients(r)]
        assert choice_replace or (n <= len(relevant_recipes))
        return np.random.choice(relevant_recipes, n, replace=choice_replace)

    @classmethod
    def from_dict(cls, obj_dict: Dict[str, Any]) -> Recipe:
        """Construct the canonical recipe described by a serialized ingredient dictionary.

        Args:
            obj_dict (Dict[str, Any]): Named cooking-state, event, or configuration fields
                consumed by this operation.

        Returns:
            Recipe: Reconstructed, loaded, or copied Recipe instance with the fields described
                above.
        """
        return cls(**obj_dict)


class ObjectState(object):
    """State of an object in OvercookedGridworld.

    Args:
        name (str): Identifier selecting the environment, algorithm, component, or named
            resource used by this operation.
        position (Tuple[int, int]): Grid coordinate in the ordering used by this
            environment; movement and collision checks use the same ordering.
        kwargs (Any): Additional named options forwarded to the wrapped implementation or
            configuration builder. Accepted for interface compatibility; this implementation
            does not read it directly.
    """

    def __init__(self, name: str, position: Tuple[int, int], **kwargs: Any) -> None:
        """name (str): The name of the object
        position (int, int): Tuple for the current location of the object.

        Args:
            name (str): Identifier selecting the environment, algorithm, component, or named
                resource used by this operation.
            position (Tuple[int, int]): Grid coordinate in the ordering used by this
                environment; movement and collision checks use the same ordering.
            kwargs (Any): Additional named options forwarded to the wrapped implementation or
                configuration builder. Accepted for interface compatibility; this implementation
                does not read it directly.

        Returns:
            None: Initializes the instance in place.
        """
        self.name = name
        self._position = tuple(position)

    @property
    def position(self) -> Tuple[int, int]:
        """Return the object's grid position.

        Returns:
            Tuple[int, int]: Object grid coordinate in (x, y) order.
        """
        return self._position

    @position.setter
    def position(self, new_pos: Tuple[int, int]) -> None:
        """Replace the object's stored grid position.

        Args:
            new_pos (Tuple[int, int]): Grid coordinate in the ordering used by this environment;
                movement and collision checks use the same ordering.

        Returns:
            None: No value is returned.
        """
        self._position = new_pos

    def is_valid(self) -> bool:
        """Return whether the object is one of the supported non-soup item types.

        Returns:
            bool: whether the object is one of the supported non-soup item types.
        """
        return self.name in ["onion", "tomato", "dish"]

    def deepcopy(self) -> ObjectState:
        """Create an independent object with the same type and position.

        Returns:
            ObjectState: Reconstructed, loaded, or copied ObjectState instance with the fields
                described above.
        """
        return ObjectState(self.name, self.position)

    def __eq__(self, other: ObjectState) -> bool:
        """Compare object type, name, and position.

        Args:
            other (ObjectState): Other instance whose stored state is compared with this
                instance.

        Returns:
            bool: Compare object type, name, and position.
        """
        return (
            isinstance(other, ObjectState)
            and self.name == other.name
            and self.position == other.position
        )

    def __hash__(self) -> int:
        """Hash the object name and position.

        Returns:
            int: Hash the object name and position.
        """
        return hash((self.name, self.position))

    def __repr__(self) -> str:
        """Format the object name and grid position.

        Returns:
            str: Format the object name and grid position.
        """
        return "{}@{}".format(self.name, self.position)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the object name and position.

        Returns:
            Dict[str, Any]: Serialize the object name and position.
        """
        return {"name": self.name, "position": self.position}

    @classmethod
    def from_dict(cls, obj_dict: Dict[str, Any]) -> ObjectState:
        """Copy a serialized object dictionary and reconstruct its state.

        Args:
            obj_dict (Dict[str, Any]): Named cooking-state, event, or configuration fields
                consumed by this operation.

        Returns:
            ObjectState: Reconstructed, loaded, or copied ObjectState instance with the fields
                described above.
        """
        obj_dict = copy.deepcopy(obj_dict)
        return ObjectState(**obj_dict)


class SoupState(ObjectState):
    """Soup object tracking ingredient objects, position, and cooking progress.

    Negative cooking ticks mean idle; starting cooking fixes a recipe, and advancing ticks
    eventually makes the soup ready for pickup and delivery.

    Args:
        position (Tuple[int, int]): Grid coordinate in the ordering used by this
            environment; movement and collision checks use the same ordering.
        ingredients (Sequence[ObjectState]): Ingredient objects already present in the soup,
            retaining their object state. Defaults to ``()``.
        cooking_tick (int): Elapsed or required cooking ticks; the soup state determines
            when cooking has started. Defaults to ``-1``.
        cook_time (Optional[int]): Elapsed or required cooking ticks; the soup state
            determines when cooking has started. Defaults to ``None``.
        book: Layout settings retained through cooking and copying.
        kwargs (Any): Additional named options forwarded to the wrapped implementation or
            configuration builder. Accepted for interface compatibility; this implementation
            does not read it directly.
    """

    def __init__(
        self,
        position: Tuple[int, int],
        ingredients: Sequence[ObjectState] = (),
        cooking_tick: int = -1,
        cook_time: Optional[int] = None,
        book: Optional[_RecipeBook] = None,
        **kwargs: Any,
    ) -> None:
        """Represents a soup object. An object becomes a soup the instant it is placed in a pot. The
        soup's recipe is a list of ingredient names used to create it. A soup's recipe is undetermined
        until it has begun cooking.

        position (tuple): (x, y) coordinates in the grid
        ingredients (list(ObjectState)): Objects that have been used to cook this soup. Determines @property recipe
        cooking (int): How long the soup has been cooking for. -1 means cooking hasn't started yet
        cook_time(int): How long soup needs to be cooked, used only mostly for getting soup from dict with supplied cook_time, if None self.recipe.time is used

        Args:
            position (Tuple[int, int]): Grid coordinate in the ordering used by this
                environment; movement and collision checks use the same ordering.
            ingredients (Sequence[ObjectState]): Ingredient objects already present in the soup,
                retaining their object state. Defaults to ``()``.
            cooking_tick (int): Elapsed or required cooking ticks; the soup state determines
                when cooking has started. Defaults to ``-1``.
            cook_time (Optional[int]): Elapsed or required cooking ticks; the soup state
                determines when cooking has started. Defaults to ``None``.
            book: Recipe settings retained for this soup, including when copied.
            kwargs (Any): Additional named options forwarded to the wrapped implementation or
                configuration builder. Accepted for interface compatibility; this implementation
                does not read it directly.

        Returns:
            None: Initializes the instance in place.
        """
        super(SoupState, self).__init__("soup", position)
        self._book = book or _default_recipes.get()
        self._ingredients = list(ingredients)
        self._cooking_tick = cooking_tick
        self._recipe = None
        self._cook_time = cook_time

    def __eq__(self, other: SoupState) -> bool:
        """Compare soup identity fields, cooking tick, and corresponding ingredient objects.

        Args:
            other (SoupState): Other instance whose stored state is compared with this instance.

        Returns:
            bool: Compare soup identity fields, cooking tick, and corresponding ingredient
                objects.
        """
        return (
            isinstance(other, SoupState)
            and self.name == other.name
            and self.position == other.position
            and self._cooking_tick == other._cooking_tick
            and self._ingredients == other._ingredients
        )

    def __hash__(self) -> int:
        """Hash the soup's object state, ingredient objects, and cooking tick.

        Returns:
            int: Hash the soup's object state, ingredient objects, and cooking tick.
        """
        ingredient_hash = hash(tuple([hash(i) for i in self._ingredients]))
        supercls_hash = super(SoupState, self).__hash__()
        return hash((supercls_hash, self._cooking_tick, ingredient_hash))

    def __repr__(self) -> str:
        """Format soup position, ingredients, and cooking progress for inspection.

        Returns:
            str: Format soup position, ingredients, and cooking progress for inspection.
        """
        supercls_str = super(SoupState, self).__repr__()
        ingredients_str = self._ingredients.__repr__()
        return "{}\nIngredients:\t{}\nCooking Tick:\t{}".format(
            supercls_str, ingredients_str, self._cooking_tick
        )

    def __str__(self) -> str:
        """Render compact ingredient symbols with cooking progress or a ready marker.

        Returns:
            str: Number of polygon vertices used to approximate the circle.
        """
        res = "{"
        for ingredient in sorted(self.ingredients):
            res += Recipe.STR_REP[ingredient]
        if self.is_cooking:
            res += str(self._cooking_tick)
        elif self.is_ready:
            res += str("✓")
        return res

    @ObjectState.position.setter
    def position(self, new_pos: Tuple[int, int]) -> Tuple[int, int]:
        """Move the soup and every contained ingredient to the same grid position.

        Args:
            new_pos (Tuple[int, int]): Grid coordinate in the ordering used by this environment;
                movement and collision checks use the same ordering.

        Returns:
            Tuple[int, int]: Object grid coordinate in (x, y) order.
        """
        self._position = new_pos
        for ingredient in self._ingredients:
            ingredient.position = new_pos

    @property
    def ingredients(self) -> List[str]:
        """Return ingredient names in the current insertion order.

        Returns:
            List[str]: Ingredient names, including multiplicity; recipes use a canonical sorted
                tuple.
        """
        return [ingredient.name for ingredient in self._ingredients]

    @property
    def is_cooking(self) -> bool:
        """Return whether cooking has started but the soup is not ready.

        Returns:
            bool: whether cooking has started but the soup is not ready.
        """
        return not self.is_idle and not self.is_ready

    @property
    def recipe(self) -> Recipe:
        """Return the cached recipe once cooking has started, rejecting requests for idle soup.

        Returns:
            Recipe: Canonical recipe implied by the soup ingredient multiset.
        """
        if self.is_idle:
            raise ValueError("Recipe is not determined until soup begins cooking")
        if not self._recipe:
            self._recipe = Recipe(self.ingredients, self._book)
        return self._recipe

    @property
    def value(self) -> float:
        """Return the configured delivery value of this soup's recipe.

        Returns:
            float: Recipe delivery value or potential score after the configured bonuses and
                discounts.
        """
        return self.recipe.value

    @property
    def cook_time(self) -> int:
        """Return an explicit cooking-time override or the recipe's configured time.

        Returns:
            int: Cooking duration or remaining cooking ticks for the current recipe.
        """
        # used mostly when cook time is supplied by state dict
        if self._cook_time is not None:
            return self._cook_time
        else:
            return self.recipe.time

    @property
    def cook_time_remaining(self) -> int:
        """Return nonnegative cooking time remaining until the soup is ready.

        Returns:
            int: Cooking duration or remaining cooking ticks for the current recipe.
        """
        return max(0, self.cook_time - self._cooking_tick)

    @property
    def is_ready(self) -> bool:
        """Return whether a started soup has reached its required cooking time.

        Returns:
            bool: whether a started soup has reached its required cooking time.
        """
        if self.is_idle:
            return False
        return self._cooking_tick >= self.cook_time

    @property
    def is_idle(self) -> bool:
        """Return whether cooking has not yet started.

        Returns:
            bool: whether cooking has not yet started.
        """
        return self._cooking_tick < 0

    @property
    def is_full(self) -> bool:
        """Return whether the soup cannot accept ingredients because it is cooking/ready or at
        capacity.

        Returns:
            bool: whether the soup cannot accept ingredients because it is cooking/ready or at
                capacity.
        """
        return not self.is_idle or len(self.ingredients) >= self._book.limit

    def is_valid(self) -> bool:
        """Check ingredient positions and the configured maximum ingredient count.

        Returns:
            bool: Check ingredient positions and the configured maximum ingredient count.
        """
        if not all([ingredient.position == self.position for ingredient in self._ingredients]):
            return False
        if len(self.ingredients) > self._book.limit:
            return False
        return True

    def auto_finish(self) -> None:
        """Mark a nonempty soup as fully cooked without simulating intervening ticks.

        Returns:
            None: No value is returned.
        """
        if len(self.ingredients) == 0:
            raise ValueError("Cannot finish soup with no ingredients")
        self._cooking_tick = 0
        self._cooking_tick = self.cook_time

    def add_ingredient(self, ingredient: ObjectState) -> None:
        """Validate and append an ingredient, moving it to the soup's position.

        Args:
            ingredient (ObjectState): Ingredient object to add to the soup or inspect for recipe
                compatibility.

        Returns:
            None: No value is returned.
        """
        if ingredient.name not in Recipe.ALL_INGREDIENTS:
            raise ValueError("Invalid ingredient")
        if self.is_full:
            raise ValueError("Reached maximum number of ingredients in recipe")
        ingredient.position = self.position
        self._ingredients.append(ingredient)

    def add_ingredient_from_str(self, ingredient_str: str) -> None:
        """Create an ingredient object from its name and add it to the soup.

        Args:
            ingredient_str (str): Ingredient name used to enumerate or extend a recipe.

        Returns:
            None: No value is returned.
        """
        ingredient_obj = ObjectState(ingredient_str, self.position)
        self.add_ingredient(ingredient_obj)

    def pop_ingredient(self) -> ObjectState:
        """Remove and return the most recently added ingredient from a nonempty idle soup.

        Returns:
            ObjectState: Ingredient object removed from the soup.
        """
        if not self.is_idle:
            raise ValueError("Cannot remove an ingredient from this soup at this time")
        if len(self._ingredients) == 0:
            raise ValueError("No ingredient to remove")
        return self._ingredients.pop()

    def begin_cooking(self) -> None:
        """Start the cooking clock for a nonempty idle soup.

        Returns:
            None: No value is returned.
        """
        if not self.is_idle:
            raise ValueError("Cannot begin cooking this soup at this time")
        if len(self.ingredients) == 0:
            raise ValueError(
                "Must add at least one ingredient to soup before you can begin cooking"
            )
        self._cooking_tick = 0

    def cook(self) -> None:
        """Advance an actively cooking soup by one tick, rejecting idle or already-ready soup.

        Returns:
            None: No value is returned.
        """
        if self.is_idle:
            raise ValueError("Must begin cooking before advancing cook tick")
        if self.is_ready:
            raise ValueError("Cannot cook a soup that is already done")
        self._cooking_tick += 1

    def deepcopy(self) -> SoupState:
        """Copy the soup's position, ingredient objects, and cooking tick into a new instance.

        Returns:
            SoupState: Reconstructed, loaded, or copied SoupState instance with the fields
                described above.
        """
        return SoupState(
            self.position,
            [ingredient.deepcopy() for ingredient in self._ingredients],
            self._cooking_tick,
            cook_time=self._cook_time,
            book=self._book,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize ingredients and cooking status, including compatibility fields for older
        clients.

        Returns:
            Dict[str, Any]: Serialized ingredient objects, position, cooking tick, and
                readiness-related fields.
        """
        info_dict = super(SoupState, self).to_dict()
        ingrdients_dict = [ingredient.to_dict() for ingredient in self._ingredients]
        info_dict["_ingredients"] = ingrdients_dict
        info_dict["cooking_tick"] = self._cooking_tick
        info_dict["is_cooking"] = self.is_cooking
        info_dict["is_ready"] = self.is_ready
        info_dict["is_idle"] = self.is_idle
        # Idle soups without an override do not have a recipe yet. Keep
        # explicit durations, even when the first cooking tick is still ahead.
        use_recipe_later = self.is_idle and self._cook_time is None
        info_dict["cook_time"] = -1 if use_recipe_later else self.cook_time

        # This is for backwards compatibility w/ overcooked-demo
        # Should be removed once overcooked-demo is updated to use 'cooking_tick' instead of '_cooking_tick'
        info_dict["_cooking_tick"] = self._cooking_tick
        return info_dict

    @classmethod
    def from_dict(cls, obj_dict: Dict[str, Any]) -> SoupState:
        """Reconstruct object or soup state, accepting both legacy and current soup
        representations.

        Args:
            obj_dict (Dict[str, Any]): Named cooking-state, event, or configuration fields
                consumed by this operation.

        Returns:
            SoupState: Reconstructed, loaded, or copied SoupState instance with the fields
                described above.
        """
        obj_dict = copy.deepcopy(obj_dict)
        if obj_dict["name"] != "soup":
            return super(SoupState, cls).from_dict(obj_dict)

        if "state" in obj_dict:
            # Legacy soup representation
            ingredient, num_ingredient, time = obj_dict["state"]
            cooking_tick = -1 if time == 0 else time
            finished = time >= 20
            if ingredient == Recipe.TOMATO:
                return SoupState.get_soup(
                    obj_dict["position"],
                    num_tomatoes=num_ingredient,
                    cooking_tick=cooking_tick,
                    finished=finished,
                )
            else:
                return SoupState.get_soup(
                    obj_dict["position"],
                    num_onions=num_ingredient,
                    cooking_tick=cooking_tick,
                    finished=finished,
                )

        ingredients_objs = [
            ObjectState.from_dict(ing_dict) for ing_dict in obj_dict["_ingredients"]
        ]
        obj_dict["ingredients"] = ingredients_objs
        # The idle marker means the recipe will determine the duration when
        # cooking starts. A literal -1 duration would make it ready at tick 0.
        if obj_dict.get("cooking_tick", -1) == -1 and obj_dict.get("cook_time") == -1:
            obj_dict.pop("cook_time")
        return cls(**obj_dict)

    @classmethod
    def get_soup(
        cls,
        position: Tuple[int, int],
        num_onions: int = 1,
        num_tomatoes: int = 0,
        cooking_tick: int = -1,
        finished: bool = False,
        book: Optional[_RecipeBook] = None,
        **kwargs: Any,
    ) -> SoupState:
        """Build a soup from onion/tomato counts and optional cooking/finished settings after
        validation.

        Args:
            position (Tuple[int, int]): Grid coordinate in the ordering used by this
                environment; movement and collision checks use the same ordering.
            num_onions (int): Ingredient count used to construct or validate the soup recipe.
                Defaults to ``1``.
            num_tomatoes (int): Ingredient count used to construct or validate the soup recipe.
                Defaults to ``0``.
            cooking_tick (int): Elapsed or required cooking ticks; the soup state determines
                when cooking has started. Defaults to ``-1``.
            finished (bool): Whether the rollout has reached its terminal or stopping condition.
                Defaults to ``False``.
            book: Grid configuration for capacity and cooking time.
            kwargs (Any): Additional named options forwarded to the wrapped implementation or
                configuration builder. Accepted for interface compatibility; this implementation
                does not read it directly.

        Returns:
            SoupState: Soup object constructed with the requested ingredient counts and cooking
                progress.
        """
        if num_onions < 0 or num_tomatoes < 0:
            raise ValueError("Number of active ingredients must be positive")
        book = book or _default_recipes.get()
        if num_onions + num_tomatoes > book.limit:
            raise ValueError("Too many ingredients specified for this soup")
        if cooking_tick >= 0 and num_tomatoes + num_onions == 0:
            raise ValueError("_cooking_tick must be -1 for empty soup")
        if finished and num_tomatoes + num_onions == 0:
            raise ValueError("Empty soup cannot be finished")
        onions = [ObjectState(Recipe.ONION, position) for _ in range(num_onions)]
        tomatoes = [ObjectState(Recipe.TOMATO, position) for _ in range(num_tomatoes)]
        ingredients = onions + tomatoes
        soup = cls(position, ingredients, cooking_tick, book=book)
        if finished:
            soup.auto_finish()
        return soup


class PlayerState(object):
    """State of a player in OvercookedGridworld.

    position: (x, y) tuple representing the player's location.
    orientation: Direction.NORTH/SOUTH/EAST/WEST representing orientation.
    held_object: ObjectState representing the object held by the player, or
                 None if there is no such object.

    Args:
        position (Tuple[int, int]): Grid coordinate in the ordering used by this
            environment; movement and collision checks use the same ordering.
        orientation (Tuple[int, int]): Cardinal orientation vector indicating the direction
            the player faces.
        held_object (Optional[ObjectState]): Object carried by the player; None represents
            empty hands. Defaults to ``None``.
    """

    def __init__(
        self,
        position: Tuple[int, int],
        orientation: Tuple[int, int],
        held_object: Optional[ObjectState] = None,
    ) -> None:
        """Initialize player position, facing direction, and an optional colocated held object.

        Args:
            position (Tuple[int, int]): Grid coordinate in the ordering used by this
                environment; movement and collision checks use the same ordering.
            orientation (Tuple[int, int]): Cardinal orientation vector indicating the direction
                the player faces.
            held_object (Optional[ObjectState]): Object carried by the player; None represents
                empty hands. Defaults to ``None``.

        Returns:
            None: Initializes the instance in place.
        """
        self.position = tuple(position)
        self.orientation = tuple(orientation)
        self.held_object = held_object

        assert self.orientation in Direction.ALL_DIRECTIONS
        if self.held_object is not None:
            assert isinstance(self.held_object, ObjectState)
            assert self.held_object.position == self.position

    @property
    def pos_and_or(self) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        """Return the (position, orientation) pair used by motion planners.

        Returns:
            Tuple[Tuple[int, ...], Tuple[int, ...]]: the (position, orientation) pair used by
                motion planners.
        """
        return self.position, self.orientation

    def has_object(self) -> bool:
        """Return whether the player currently holds an object.

        Returns:
            bool: whether the player currently holds an object.
        """
        return self.held_object is not None

    def get_object(self) -> ObjectState:
        """Return the held object, asserting that one exists.

        Returns:
            ObjectState: Object at the requested position or held by the player; remove_object
                also clears its original location.
        """
        assert self.has_object()
        return self.held_object

    def set_object(self, obj: ObjectState) -> None:
        """Place an object in empty hands and synchronize its position with the player.

        Args:
            obj (ObjectState): Counter, held, or soup object manipulated by the transition or
                rendering rule.

        Returns:
            None: No value is returned.
        """
        assert not self.has_object()
        obj.position = self.position
        self.held_object = obj

    def remove_object(self) -> ObjectState:
        """Clear the player's hands and return the previously held object.

        Returns:
            ObjectState: Object at the requested position or held by the player; remove_object
                also clears its original location.
        """
        assert self.has_object()
        obj = self.held_object
        self.held_object = None
        return obj

    def update_pos_and_or(
        self, new_position: Tuple[int, int], new_orientation: Tuple[int, int]
    ) -> None:
        """Update position and facing direction, moving any held object with the player.

        Args:
            new_position (Tuple[int, int]): Grid position used by movement, distance, or
                feature-location calculations.
            new_orientation (Tuple[int, int]): Cardinal orientation vector indicating the
                direction the player faces.

        Returns:
            None: No value is returned.
        """
        self.position = new_position
        self.orientation = new_orientation
        if self.has_object():
            self.get_object().position = new_position

    def deepcopy(self) -> PlayerState:
        """Copy the player and any held object into an independent state.

        Returns:
            PlayerState: Reconstructed, loaded, or copied PlayerState instance with the fields
                described above.
        """
        new_obj = None if self.held_object is None else self.held_object.deepcopy()
        return PlayerState(self.position, self.orientation, new_obj)

    def __eq__(self, other: PlayerState) -> bool:
        """Compare player position, orientation, and held-object state.

        Args:
            other (PlayerState): Other instance whose stored state is compared with this
                instance.

        Returns:
            bool: Compare player position, orientation, and held-object state.
        """
        return (
            isinstance(other, PlayerState)
            and self.position == other.position
            and self.orientation == other.orientation
            and self.held_object == other.held_object
        )

    def __hash__(self) -> int:
        """Hash the player position, orientation, and held object.

        Returns:
            int: Hash the player position, orientation, and held object.
        """
        return hash((self.position, self.orientation, self.held_object))

    def __repr__(self) -> str:
        """Format player location, facing direction, and held object.

        Returns:
            str: Format player location, facing direction, and held object.
        """
        return "{} facing {} holding {}".format(
            self.position, self.orientation, str(self.held_object)
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize player motion state and optional held-object data.

        Returns:
            Dict[str, Any]: Serialize player motion state and optional held-object data.
        """
        return {
            "position": self.position,
            "orientation": self.orientation,
            "held_object": self.held_object.to_dict() if self.held_object is not None else None,
        }

    @staticmethod
    def from_dict(player_dict: Dict[str, Any]) -> PlayerState:
        """Reconstruct a player and its optional soup/non-soup held object from serialized data.

        Args:
            player_dict (Dict[str, Any]): Named recipe, gridworld, or serialized-player fields
                consumed by this operation.

        Returns:
            PlayerState: Reconstructed, loaded, or copied PlayerState instance with the fields
                described above.
        """
        player_dict = copy.deepcopy(player_dict)
        held_obj = player_dict.get("held_object", None)
        if held_obj is not None:
            player_dict["held_object"] = SoupState.from_dict(held_obj)
        return PlayerState(**player_dict)


class OvercookedState(object):
    """A state in OvercookedGridworld.

    Args:
        players (Sequence[PlayerState]): Player states in stable player-index order.
        objects (Dict[Tuple[int, int], ObjectState]): Objects indexed by grid position; held
            objects belong to player states separately.
        bonus_orders (Sequence[Dict[str, Any]]): Serialized recipes describing bonus orders
            or the allowed recipe set. Defaults to ``()``.
        all_orders (Sequence[Dict[str, Any]]): Serialized recipes describing bonus orders or
            the allowed recipe set. Defaults to ``()``.
        timestep (int): Step or episode counter used by the rollout, state, or stopping
            rule. Defaults to ``0``.
        kwargs (Any): Additional named options forwarded to the wrapped implementation or
            configuration builder. Accepted for interface compatibility; this implementation
            does not read it directly.
    """

    def __init__(
        self,
        players: Sequence[PlayerState],
        objects: Dict[Tuple[int, int], ObjectState],
        bonus_orders: Sequence[Dict[str, Any]] = (),
        all_orders: Sequence[Dict[str, Any]] = (),
        timestep: int = 0,
        book: Optional[_RecipeBook] = None,
        **kwargs: Any,
    ) -> None:
        """players (list(PlayerState)): Currently active PlayerStates (index corresponds to number)
        objects (dict({tuple:list(ObjectState)})):  Dictionary mapping positions (x, y) to ObjectStates.
            NOTE: Does NOT include objects held by players (they are in
            the PlayerState objects).
        bonus_orders (list(dict)):   Current orders worth a bonus
        all_orders (list(dict)):     Current orders allowed at all
        timestep (int):  The current timestep of the state

        Args:
            players (Sequence[PlayerState]): Player states in stable player-index order.
            objects (Dict[Tuple[int, int], ObjectState]): Objects indexed by grid position; held
                objects belong to player states separately.
            bonus_orders (Sequence[Dict[str, Any]]): Serialized recipes describing bonus orders
                or the allowed recipe set. Defaults to ``()``.
            all_orders (Sequence[Dict[str, Any]]): Serialized recipes describing bonus orders or
                the allowed recipe set. Defaults to ``()``.
            timestep (int): Step or episode counter used by the rollout, state, or stopping
                rule. Defaults to ``0``.
            book: Recipe settings shared by this state and its successor states.
            kwargs (Any): Additional named options forwarded to the wrapped implementation or
                configuration builder. Accepted for interface compatibility; this implementation
                does not read it directly.

        Returns:
            None: Initializes the instance in place.
        """
        self._book = book or _default_recipes.get()
        bonus_orders = [Recipe(order["ingredients"], self._book) for order in bonus_orders]
        all_orders = [Recipe(order["ingredients"], self._book) for order in all_orders]

        for pos, obj in objects.items():
            assert obj.position == pos
        self.players = tuple(players)
        self.objects = objects
        self._bonus_orders = bonus_orders
        self._all_orders = all_orders
        self.timestep = timestep

        assert len(set(self.bonus_orders)) == len(self.bonus_orders), (
            "Bonus orders must not have duplicates"
        )
        assert len(set(self.all_orders)) == len(self.all_orders), (
            "All orders must not have duplicates"
        )
        assert set(self.bonus_orders).issubset(set(self.all_orders)), (
            "Bonus orders must be a subset of all orders"
        )

    @property
    def player_positions(self) -> Tuple[Tuple[int, int], ...]:
        """Return player positions in the state's agent ordering.

        Returns:
            Tuple[Tuple[int, int], ...]: One position or cardinal orientation per player, in
                player order.
        """
        return tuple([player.position for player in self.players])

    @property
    def player_orientations(self) -> Tuple[Tuple[int, int], ...]:
        """Return player orientations in the state's agent ordering.

        Returns:
            Tuple[Tuple[int, int], ...]: One position or cardinal orientation per player, in
                player order.
        """
        return tuple([player.orientation for player in self.players])

    @property
    def players_pos_and_or(self) -> Tuple[Tuple[Tuple[int, int], Tuple[int, int]], ...]:
        """Returns a ((pos1, or1), (pos2, or2)) tuple

        Returns:
            Tuple[Tuple[Tuple[int, int], Tuple[int, int]], ...]: One position/orientation pair
                per player.
        """
        return tuple(zip(*[self.player_positions, self.player_orientations]))

    @property
    def unowned_objects_by_type(self) -> Dict[str, List[ObjectState]]:
        """Returns dictionary of (obj_name: ObjState)
        for all objects in the environment, NOT including
        ones held by players.

        Returns:
            Dict[str, List[ObjectState]]: Objects grouped by their ingredient, dish, or soup
                name.
        """
        objects_by_type = defaultdict(list)
        for _pos, obj in self.objects.items():
            objects_by_type[obj.name].append(obj)
        return objects_by_type

    @property
    def player_objects_by_type(self) -> Dict[str, List[ObjectState]]:
        """Returns dictionary of (obj_name: ObjState)
        for all objects held by players.

        Returns:
            Dict[str, List[ObjectState]]: Objects grouped by their ingredient, dish, or soup
                name.
        """
        player_objects = defaultdict(list)
        for player in self.players:
            if player.has_object():
                player_obj = player.get_object()
                player_objects[player_obj.name].append(player_obj)
        return player_objects

    @property
    def all_objects_by_type(self) -> Dict[str, List[ObjectState]]:
        """Returns dictionary of (obj_name: ObjState)
        for all objects in the environment, including
        ones held by players.

        Returns:
            Dict[str, List[ObjectState]]: Objects grouped by their ingredient, dish, or soup
                name.
        """
        all_objs_by_type = self.unowned_objects_by_type.copy()
        for obj_type, player_objs in self.player_objects_by_type.items():
            all_objs_by_type[obj_type].extend(player_objs)
        return all_objs_by_type

    @property
    def all_objects_list(self) -> List[ObjectState]:
        """Flatten all object-type groups into one list.

        Returns:
            List[ObjectState]: All loose and held objects in the state.
        """
        all_objects_lists = list(self.all_objects_by_type.values()) + [[], []]

        return reduce(lambda x, y: x + y, all_objects_lists)

    @property
    def all_orders(self) -> List[Recipe]:
        """Return sorted permitted recipes, defaulting to all recipes when no restriction is
        stored.

        Returns:
            List[Recipe]: Sorted recipes allowed for delivery or receiving bonus rewards.
        """
        return sorted(self._all_orders or self._book.all_recipes())

    @property
    def bonus_orders(self) -> List[Recipe]:
        """Return the sorted recipes currently eligible for bonus delivery rewards.

        Returns:
            List[Recipe]: Sorted recipes allowed for delivery or receiving bonus rewards.
        """
        return sorted(self._bonus_orders)

    def has_object(self, pos: Tuple[int, int]) -> bool:
        """Return whether an unheld object occupies the requested position.

        Args:
            pos (Tuple[int, int]): Grid coordinate in the ordering used by this environment;
                movement and collision checks use the same ordering.

        Returns:
            bool: whether an unheld object occupies the requested position.
        """
        return pos in self.objects

    def get_object(self, pos: Tuple[int, int]) -> ObjectState:
        """Return the object at a position, asserting that the position is occupied.

        Args:
            pos (Tuple[int, int]): Grid coordinate in the ordering used by this environment;
                movement and collision checks use the same ordering.

        Returns:
            ObjectState: Object at the requested position or held by the player; remove_object
                also clears its original location.
        """
        assert self.has_object(pos)
        return self.objects[pos]

    def add_object(self, obj: ObjectState, pos: Optional[Tuple[int, int]] = None) -> None:
        """Place an object at an empty position and synchronize its stored coordinates.

        Args:
            obj (ObjectState): Counter, held, or soup object manipulated by the transition or
                rendering rule.
            pos (Optional[Tuple[int, int]]): Grid coordinate in the ordering used by this
                environment; movement and collision checks use the same ordering. Defaults to
                ``None``.

        Returns:
            None: No value is returned.
        """
        if pos is None:
            pos = obj.position

        assert not self.has_object(pos)
        obj.position = pos
        self.objects[pos] = obj

    def remove_object(self, pos: Tuple[int, int]) -> ObjectState:
        """Remove and return the object occupying the requested position.

        Args:
            pos (Tuple[int, int]): Grid coordinate in the ordering used by this environment;
                movement and collision checks use the same ordering.

        Returns:
            ObjectState: Object at the requested position or held by the player; remove_object
                also clears its original location.
        """
        assert self.has_object(pos)
        obj = self.objects[pos]
        del self.objects[pos]
        return obj

    def reverse_players(self) -> OvercookedState:
        """Reverse player ordering in place and return this state.

        Returns:
            OvercookedState: Reverse player ordering in place and return this state.
        """
        reversed = []
        for player in self.players:
            reversed.insert(0, player)
        self.players = tuple(reversed)
        return self

    @classmethod
    def from_players_pos_and_or(
        cls,
        players_pos_and_or: Sequence[Tuple[Tuple[int, int], Tuple[int, int]]],
        bonus_orders: Sequence[Dict[str, Any]] = (),
        all_orders: Sequence[Dict[str, Any]] = (),
        book: Optional[_RecipeBook] = None,
    ) -> OvercookedState:
        """Make a dummy OvercookedState with no objects based on the passed in player
        positions and orientations and order list

        Args:
            players_pos_and_or (Sequence[Tuple[Tuple[int, int], Tuple[int, int]]]): One
                position/orientation pair per player, in stable player order.
            bonus_orders (Sequence[Dict[str, Any]]): Serialized recipes describing bonus orders
                or the allowed recipe set. Defaults to ``()``.
            all_orders (Sequence[Dict[str, Any]]): Serialized recipes describing bonus orders or
                the allowed recipe set. Defaults to ``()``.

            book: Recipe settings for the new state.

        Returns:
            OvercookedState: Reconstructed, loaded, or copied OvercookedState instance with the
                fields described above.
        """
        return cls(
            [PlayerState(*player_pos_and_or) for player_pos_and_or in players_pos_and_or],
            objects={},
            bonus_orders=bonus_orders,
            all_orders=all_orders,
            book=book,
        )

    @classmethod
    def from_player_positions(
        cls,
        player_positions: Sequence[Tuple[int, int]],
        bonus_orders: Sequence[Dict[str, Any]] = (),
        all_orders: Sequence[Dict[str, Any]] = (),
        book: Optional[_RecipeBook] = None,
    ) -> OvercookedState:
        """Make a dummy OvercookedState with no objects and with players facing
        North based on the passed in player positions and order list

        Args:
            player_positions (Sequence[Tuple[int, int]]): Player grid positions in player-index
                order.
            bonus_orders (Sequence[Dict[str, Any]]): Serialized recipes describing bonus orders
                or the allowed recipe set. Defaults to ``()``.
            all_orders (Sequence[Dict[str, Any]]): Serialized recipes describing bonus orders or
                the allowed recipe set. Defaults to ``()``.

            book: Recipe settings for the new state.

        Returns:
            OvercookedState: Reconstructed, loaded, or copied OvercookedState instance with the
                fields described above.
        """
        dummy_pos_and_or = [(pos, Direction.NORTH) for pos in player_positions]
        return cls.from_players_pos_and_or(dummy_pos_and_or, bonus_orders, all_orders, book)

    def deepcopy(self) -> OvercookedState:
        """Copy players, objects, order lists, and timestep into an independent state.

        Returns:
            OvercookedState: Reconstructed, loaded, or copied OvercookedState instance with the
                fields described above.
        """
        return OvercookedState(
            players=[player.deepcopy() for player in self.players],
            objects={pos: obj.deepcopy() for pos, obj in self.objects.items()},
            bonus_orders=[order.to_dict() for order in self.bonus_orders],
            all_orders=[order.to_dict() for order in self.all_orders],
            timestep=self.timestep,
            book=self._book,
        )

    def time_independent_equal(self, other: object) -> bool:
        """Compare players, objects, and orders while ignoring the timestep.

        Args:
            other: Candidate planner state or unrelated object.

        Returns:
            True for matching grid contents and players in the same player order.
        """
        return (
            isinstance(other, OvercookedState)
            and self.players == other.players
            and self.objects == other.objects
            and self.all_orders == other.all_orders
            and self.bonus_orders == other.bonus_orders
        )

    def __eq__(self, other: object) -> bool:
        """Compare complete state contents, including the timestep.

        Args:
            other: Candidate planner state or unrelated object.

        Returns:
            True for the same configuration at the same point in an episode.
        """
        return (
            isinstance(other, OvercookedState)
            and self.timestep == other.timestep
            and self.time_independent_equal(other)
        )

    def __hash__(self) -> int:
        """Hash players, objects, and orders without including the timestep.

        Returns:
            A planner key independent of the order in which objects were placed.
        """
        # Two action sequences can leave the same items on the same counters.
        # Match dictionary equality even when those items were added in reverse
        # order. Keep player order significant and retain time-independent hashing.
        objects = frozenset(self.objects.items())
        return hash((self.players, objects, tuple(self.bonus_orders), tuple(self.all_orders)))

    def __str__(self) -> str:
        """Format players, objects, order lists, and timestep for inspection.

        Returns:
            str: Format players, objects, order lists, and timestep for inspection.
        """
        return "Players: {}, Objects: {}, Bonus orders: {} All orders: {} Timestep: {}".format(
            str(self.players),
            str(list(self.objects.values())),
            str(self.bonus_orders),
            str(self.all_orders),
            str(self.timestep),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the full state into player, object, order, and timestep records.

        Returns:
            Dict[str, Any]: Serialize the full state into player, object, order, and timestep
                records.
        """
        return {
            "players": [p.to_dict() for p in self.players],
            "objects": [obj.to_dict() for obj in self.objects.values()],
            "bonus_orders": [order.to_dict() for order in self.bonus_orders],
            "all_orders": [order.to_dict() for order in self.all_orders],
            "timestep": self.timestep,
        }

    @staticmethod
    def from_dict(
        state_dict: Dict[str, Any],
        *,
        book: Optional[_RecipeBook] = None,
    ) -> OvercookedState:
        """Reconstruct players and position-indexed objects from a serialized state dictionary.

        Args:
            state_dict: Serialized players, objects, orders and timestep.
            book: Recipe settings for this state and all nested objects.
                If omitted, use the current context's default settings.

        Returns:
            OvercookedState: Reconstructed, loaded, or copied OvercookedState instance with the
                fields described above.
        """
        # A player can hold a soup, and the grid can contain other soups.
        # Decode the entire object tree under one recipe book without changing
        # the caller's default when environments are interleaved or decoding fails.
        token = _default_recipes.set(book) if book is not None else None
        try:
            state_dict = copy.deepcopy(state_dict)
            state_dict["players"] = [PlayerState.from_dict(p) for p in state_dict["players"]]
            object_list = [SoupState.from_dict(o) for o in state_dict["objects"]]
            state_dict["objects"] = {ob.position: ob for ob in object_list}
            return OvercookedState(**state_dict)
        finally:
            if token is not None:
                _default_recipes.reset(token)


BASE_REW_SHAPING_PARAMS = {
    "PLACEMENT_IN_POT_REW": 3,
    "DISH_PICKUP_REWARD": 3,
    "SOUP_PICKUP_REWARD": 5,
    "DISH_DISP_DISTANCE_REW": 0,
    "POT_DISTANCE_REW": 0,
    "SOUP_DISTANCE_REW": 0,
}

EVENT_TYPES = [
    # Tomato events
    "tomato_pickup",
    "useful_tomato_pickup",
    "tomato_drop",
    "useful_tomato_drop",
    "potting_tomato",
    # Onion events
    "onion_pickup",
    "useful_onion_pickup",
    "onion_drop",
    "useful_onion_drop",
    "potting_onion",
    # Dish events
    "dish_pickup",
    "useful_dish_pickup",
    "dish_drop",
    "useful_dish_drop",
    # Soup events
    "soup_pickup",
    "soup_delivery",
    "soup_drop",
    # Potting events
    "optimal_onion_potting",
    "optimal_tomato_potting",
    "viable_onion_potting",
    "viable_tomato_potting",
    "catastrophic_onion_potting",
    "catastrophic_tomato_potting",
    "useless_onion_potting",
    "useless_tomato_potting",
]

POTENTIAL_CONSTANTS = {
    "default": {
        "max_delivery_steps": 10,
        "max_pickup_steps": 10,
        "pot_onion_steps": 10,
        "pot_tomato_steps": 10,
    },
    "mdp_test_tomato": {
        "max_delivery_steps": 4,
        "max_pickup_steps": 4,
        "pot_onion_steps": 5,
        "pot_tomato_steps": 6,
    },
}


class OvercookedGridworld(object):
    """An MDP grid world based off of the Overcooked game.

    Importantly, an OvercookedGridworld object has no state. Once initialized,
    all instance attributes will stay fixed.

    TODO: clean the organization of this class further.

    Args:
        terrain (Sequence[Sequence[str]]): Row-major terrain cells or layout symbols
            defining walkable and occupied locations.
        start_player_positions (Sequence[Tuple[int, int]]): Player grid positions in
            player-index order.
        start_bonus_orders (Sequence[Dict[str, Any]]): Serialized ingredient recipes
            defining available or bonus-reward orders. Defaults to ``()``.
        rew_shaping_params (Optional[Dict[str, Any]]): Named recipe, gridworld, or
            serialized-player fields consumed by this operation. Defaults to ``None``.
        layout_name (str): Named layout, object, ingredient state, or sprite variant
            selected by this operation. Defaults to ``'unnamed_layout'``.
        start_all_orders (Sequence[Dict[str, Any]]): Serialized ingredient recipes defining
            available or bonus-reward orders. Defaults to ``()``.
        num_items_for_soup (int): Ingredient count used to construct or validate the soup
            recipe. Defaults to ``3``.
        order_bonus (float): Reward multiplier applied when a delivered recipe is a bonus
            order. Defaults to ``2``.
        start_state: Optional state or serialized state to copy on each reset.
        old_dynamics (bool): Whether to use the compatibility transition rules for the older
            cooking dynamics. Defaults to ``False``.
        kwargs (Any): Additional named options forwarded to the wrapped implementation or
            configuration builder.
    """

    #########################
    # INSTANTIATION METHODS #
    #########################

    def __init__(
        self,
        terrain: Sequence[Sequence[str]],
        start_player_positions: Sequence[Tuple[int, int]],
        start_bonus_orders: Sequence[Dict[str, Any]] = (),
        rew_shaping_params: Optional[Dict[str, Any]] = None,
        layout_name: str = "unnamed_layout",
        start_all_orders: Sequence[Dict[str, Any]] = (),
        num_items_for_soup: int = 3,
        order_bonus: float = 2,
        start_state: Optional[Union[OvercookedState, Dict[str, Any]]] = None,
        old_dynamics: bool = False,
        **kwargs: Any,
    ) -> None:
        """terrain: a matrix of strings that encode the MDP layout
        layout_name: string identifier of the layout
        start_player_positions: tuple of positions for both players' starting positions
        start_bonus_orders: List of recipes dicts that are worth a bonus
        rew_shaping_params: reward given for completion of specific subgoals
        all_orders: List of all available order dicts the players can make, defaults to all possible recipes if empy list provided
        num_items_for_soup: Maximum number of ingredients that can be placed in a soup
        order_bonus: Multiplicative factor for serving a bonus recipe
        start_state: Default start state returned by get_standard_start_state

        Args:
            terrain (Sequence[Sequence[str]]): Row-major terrain cells or layout symbols
                defining walkable and occupied locations.
            start_player_positions (Sequence[Tuple[int, int]]): Player grid positions in
                player-index order.
            start_bonus_orders (Sequence[Dict[str, Any]]): Serialized ingredient recipes
                defining available or bonus-reward orders. Defaults to ``()``.
            rew_shaping_params (Optional[Dict[str, Any]]): Named recipe, gridworld, or
                serialized-player fields consumed by this operation. Defaults to ``None``.
            layout_name (str): Named layout, object, ingredient state, or sprite variant
                selected by this operation. Defaults to ``'unnamed_layout'``.
            start_all_orders (Sequence[Dict[str, Any]]): Serialized ingredient recipes defining
                available or bonus-reward orders. Defaults to ``()``.
            num_items_for_soup (int): Ingredient count used to construct or validate the soup
                recipe. Defaults to ``3``.
            order_bonus (float): Reward multiplier applied when a delivered recipe is a bonus
                order. Defaults to ``2``.
            start_state: Optional state or serialized state. Its orders and
                soups are resolved using the final recipe settings of this grid.
            old_dynamics (bool): Whether to use the compatibility transition rules for the older
                cooking dynamics. Defaults to ``False``.
            kwargs (Any): Additional named options forwarded to the wrapped implementation or
                configuration builder.

        Returns:
            None: Initializes the instance in place.
        """
        self._configure_recipes(start_all_orders, num_items_for_soup, **kwargs)
        self.start_all_orders = (
            start_all_orders
            or [recipe.to_dict() for recipe in self.recipe_book.all_recipes()]
        )
        if old_dynamics:
            assert all(
                len(order["ingredients"]) == self.recipe_book.limit
                for order in self.start_all_orders
            ), (
                "Old dynamics require orders matching the configured soup capacity"
            )
        self.height = len(terrain)
        self.width = len(terrain[0])
        self.shape = (self.width, self.height)
        self.terrain_mtx = terrain
        self.terrain_pos_dict = self._get_terrain_type_pos_dict()
        self.start_player_positions = start_player_positions
        self.num_players = len(start_player_positions)
        self.start_bonus_orders = start_bonus_orders
        self.reward_shaping_params = (
            BASE_REW_SHAPING_PARAMS if rew_shaping_params is None else rew_shaping_params
        )
        self.layout_name = layout_name
        self.order_bonus = order_bonus
        # A layout file may contain an initial soup or a held object. Decoding
        # it before applying overrides can borrow another layout's ingredient
        # limit and timers. Keep a private template for subsequent resets.
        if isinstance(start_state, OvercookedState):
            start_state = start_state.to_dict()
        self.start_state: Optional[OvercookedState] = (
            OvercookedState.from_dict(start_state, book=self.recipe_book)
            if start_state is not None
            else None
        )
        self._opt_recipe_discount_cache = {}
        self._opt_recipe_cache = {}
        self._prev_potential_params = {}
        # determines whether to start cooking automatically once 3 items are in the pot
        self.old_dynamics = old_dynamics

    @staticmethod
    def from_layout_name(layout_name: str, **params_to_overwrite: Any) -> OvercookedGridworld:
        """Generates an OvercookedGridworld instance from a layout file.

        One can overwrite the default mdp configuration using partial_mdp_config.

        Args:
            layout_name (str): Named layout, object, ingredient state, or sprite variant
                selected by this operation.
            params_to_overwrite (Any): Additional named options forwarded to the wrapped
                implementation or configuration builder.

        Returns:
            OvercookedGridworld: Reconstructed, loaded, or copied OvercookedGridworld instance
                with the fields described above.
        """
        params_to_overwrite = params_to_overwrite.copy()
        base_layout_params = read_layout_dict(layout_name)

        grid = base_layout_params["grid"]
        del base_layout_params["grid"]
        base_layout_params["layout_name"] = layout_name

        # Clean grid
        grid = [layout_row.strip() for layout_row in grid.split("\n")]

        return OvercookedGridworld.from_grid(grid, base_layout_params, params_to_overwrite)

    @staticmethod
    def from_grid(
        layout_grid: Sequence[Sequence[str]],
        base_layout_params: Dict[str, Any] = {},
        params_to_overwrite: Dict[str, Any] = {},
        debug: bool = False,
    ) -> OvercookedGridworld:
        """Returns instance of OvercookedGridworld with terrain and starting
        positions derived from layout_grid.
        One can override default configuration parameters of the mdp in
        partial_mdp_config.

        Args:
            layout_grid (Sequence[Sequence[str]]): Row-major terrain cells or layout symbols
                defining walkable and occupied locations.
            base_layout_params (Dict[str, Any]): Fixed gridworld or procedural-layout parameters
                merged with sampled settings. Defaults to ``{}``.
            params_to_overwrite (Dict[str, Any]): Named recipe, gridworld, or serialized-player
                fields consumed by this operation. Defaults to ``{}``.
            debug (bool): Whether to enable the named diagnostic, rendering, recomputation, or
                plotting behavior. Defaults to ``False``.

        Returns:
            OvercookedGridworld: Reconstructed, loaded, or copied OvercookedGridworld instance
                with the fields described above.
        """
        mdp_config = copy.deepcopy(base_layout_params)

        layout_grid = [[c for c in row] for row in layout_grid]
        OvercookedGridworld._assert_valid_grid(layout_grid)

        if "layout_name" not in mdp_config:
            layout_name = "|".join(["".join(line) for line in layout_grid])
            mdp_config["layout_name"] = layout_name

        player_positions = [None] * 9
        for y, row in enumerate(layout_grid):
            for x, c in enumerate(row):
                if c in ["1", "2", "3", "4", "5", "6", "7", "8", "9"]:
                    layout_grid[y][x] = " "

                    # -1 is to account for the fact that player indexing starts from 1 rather than 0
                    assert player_positions[int(c) - 1] is None, "Duplicate player in grid"
                    player_positions[int(c) - 1] = (x, y)

        num_players = len([x for x in player_positions if x is not None])
        player_positions = player_positions[:num_players]

        # After removing player positions from grid we have a terrain mtx
        mdp_config["terrain"] = layout_grid
        mdp_config["start_player_positions"] = player_positions

        for k, v in params_to_overwrite.items():
            curr_val = mdp_config.get(k, None)
            if debug:
                print(
                    "Overwriting mdp layout standard config value {}:{} -> {}".format(
                        k, curr_val, v
                    )
                )
            mdp_config[k] = v

        return OvercookedGridworld(**mdp_config)

    def _configure_recipes(
        self, start_all_orders: Sequence[Dict[str, Any]], num_items_for_soup: int, **kwargs: Any
    ) -> None:
        """Collect MDP recipe settings and apply them to the shared Recipe configuration.

        Args:
            start_all_orders (Sequence[Dict[str, Any]]): Serialized ingredient recipes defining
                available or bonus-reward orders.
            num_items_for_soup (int): Ingredient count used to construct or validate the soup
                recipe.
            kwargs (Any): Additional named options forwarded to the wrapped implementation or
                configuration builder.

        Returns:
            None: No value is returned.
        """
        capacity = kwargs.pop("max_num_ingredients", num_items_for_soup)
        self.recipe_config = {
            "num_items_for_soup": capacity,
            "all_orders": copy.deepcopy(start_all_orders),
            **kwargs,
        }
        _default_recipes.set(self.recipe_book)

    @cached_property
    def recipe_book(self) -> _RecipeBook:
        """Resolve this grid's own cache, including grids read from bundled planners.

        Returns:
            _RecipeBook: Stable recipe settings independent of other active layouts.
        """
        return _RecipeBook(self.recipe_config)

    #####################
    # BASIC CLASS UTILS #
    #####################

    def __eq__(self, other: object) -> bool:
        """Check layout, initial conditions, transition rules and reward settings.

        Args:
            other: Candidate grid or unrelated object.

        Returns:
            True when both grids can use the same cached planner.
        """
        return (
            isinstance(other, OvercookedGridworld)
            and np.array_equal(self.terrain_mtx, other.terrain_mtx)
            and self.start_player_positions == other.start_player_positions
            and self.start_bonus_orders == other.start_bonus_orders
            and self.start_all_orders == other.start_all_orders
            and self.reward_shaping_params == other.reward_shaping_params
            and self.layout_name == other.layout_name
            and self.old_dynamics == other.old_dynamics
            and self.order_bonus == other.order_bonus
            and self.start_state == other.start_state
            and self._recipe_options == other._recipe_options
        )

    @property
    def _recipe_options(self) -> Dict[str, Any]:
        """Separate recipe settings from the resolved order list.

        Returns:
            Constructor options for capacity, rewards and timing. An implicit
            set of all orders and its explicit copy share start_all_orders.
        """
        return {key: value for key, value in self.recipe_config.items() if key != "all_orders"}

    def copy(self) -> OvercookedGridworld:
        """Rebuild this grid with independent mutable settings and initial state.

        Returns:
            A grid with the same initial conditions, dynamics and rewards.
        """
        return OvercookedGridworld(**self.mdp_params)

    @property
    def mdp_params(self) -> Dict[str, Any]:
        """Return the layout and starting-condition parameters used to describe this MDP.

        Returns:
            Detached constructor arguments for copies and trajectories. Explicit
            initial states use the same record format as layout files.
        """
        params = {
            "layout_name": self.layout_name,
            "terrain": self.terrain_mtx,
            "start_player_positions": self.start_player_positions,
            "start_bonus_orders": self.start_bonus_orders,
            "rew_shaping_params": self.reward_shaping_params,
            "start_all_orders": self.start_all_orders,
            "old_dynamics": self.old_dynamics,
            "order_bonus": self.order_bonus,
            **self._recipe_options,
        }
        if self.start_state is not None:
            params["start_state"] = self.start_state.to_dict()
        return copy.deepcopy(params)

    ##############
    # GAME LOGIC #
    ##############

    def get_actions(self, state: OvercookedState) -> List[Sequence[Union[Tuple[int, int], str]]]:
        """Returns the list of lists of valid actions for 'state'.

        The ith element of the list is the list of valid actions that player i
        can take.

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.

        Returns:
            List[Sequence[Union[Tuple[int, int], str]]]: Returns the list of lists of valid
                actions for 'state'.
        """
        self._check_valid_state(state)
        return [self._get_player_actions(state, i) for i in range(len(state.players))]

    @staticmethod
    def _get_player_actions(
        state: OvercookedState, player_num: int
    ) -> Sequence[Union[Tuple[int, int], str]]:
        """All actions are allowed to all players in all states.

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep. Accepted for interface compatibility; this
                implementation does not read it directly.
            player_num (int): Index of the player whose action or observation is selected.
                Accepted for interface compatibility; this implementation does not read it
                directly.

        Returns:
            Sequence[Union[Tuple[int, int], str]]: Full movement, STAY, and interaction action
                vocabulary for the player.
        """
        return Action.ALL_ACTIONS

    def _check_action(
        self, state: OvercookedState, joint_action: Tuple[Union[Tuple[int, int], str], ...]
    ) -> None:
        """Validate each player action against the legal joint-action components for the state.

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.
            joint_action (Tuple[Union[Tuple[int, int], str], ...]): One movement vector or
                interaction action per Overcooked player, in player-index order.

        Returns:
            None. The input state remains unchanged.

        Raises:
            ValueError: A player is missing, an extra action was supplied or
                an action is illegal for the corresponding player.
        """
        # zip alone silently drops extra actions and may leave an incomplete
        # joint move to be discovered partway through collision handling.
        if len(joint_action) != self.num_players or len(state.players) != self.num_players:
            raise ValueError(f"Expected {self.num_players} players and one action per player")
        for p_action, p_legal_actions in zip(joint_action, self.get_actions(state)):
            if p_action not in p_legal_actions:
                raise ValueError(f"Illegal action {p_action!r}")

    def get_standard_start_state(self) -> OvercookedState:
        """Return the configured explicit start state or construct one from starting positions and
        orders.

        Returns:
            OvercookedState: Initial players, objects, orders, and timestep for the selected
                layout.
        """
        if self.start_state is not None:
            return self.start_state.deepcopy()
        start_state = OvercookedState.from_player_positions(
            self.start_player_positions,
            bonus_orders=self.start_bonus_orders,
            all_orders=self.start_all_orders,
            book=self.recipe_book,
        )
        return start_state

    def get_random_start_state_fn(
        self, random_start_pos: bool = False, rnd_obj_prob_thresh: float = 0.0
    ) -> Callable[[], OvercookedState]:
        """Return a factory for randomized start states with optional random positions and objects.

        Args:
            random_start_pos (bool): Whether to randomize the corresponding initial layout or
                player state. Defaults to ``False``. Accepted for interface compatibility; this
                implementation does not read it directly.
            rnd_obj_prob_thresh (float): Probability threshold controlling random initial object
                placement. Defaults to ``0.0``. Accepted for interface compatibility; this
                implementation does not read it directly.

        Returns:
            Callable[[], OvercookedState]: Factory sampling an initial state under the
                configured position/object randomization.
        """

        def start_state_fn() -> OvercookedState:
            """Sample one start state using the position and object randomization captured by the
            factory.

            Returns:
                OvercookedState: Initial players, objects, orders, and timestep for the selected
                    layout.
            """
            if random_start_pos:
                valid_positions = self.get_valid_joint_player_positions()
                start_pos = valid_positions[np.random.choice(len(valid_positions))]
            else:
                start_pos = self.start_player_positions

            start_state = OvercookedState.from_player_positions(
                start_pos,
                bonus_orders=self.start_bonus_orders,
                all_orders=self.start_all_orders,
                book=self.recipe_book,
            )

            if rnd_obj_prob_thresh == 0:
                return start_state

            # Arbitrary hard-coding for randomization of objects
            # For each pot, add a random number of onions and tomatoes with prob rnd_obj_prob_thresh
            # Begin the soup cooking with probability rnd_obj_prob_thresh
            pots = self.get_pot_states(start_state)["empty"]
            upper = self.recipe_book.limit + 1
            for pot_loc in pots:
                p = np.random.rand()
                if p < rnd_obj_prob_thresh:
                    n = int(np.random.randint(low=1, high=upper))
                    m = int(np.random.randint(low=0, high=upper - n))
                    q = np.random.rand()
                    cooking_tick = 0 if q < rnd_obj_prob_thresh else -1
                    start_state.objects[pot_loc] = SoupState.get_soup(
                        pot_loc,
                        num_onions=n,
                        num_tomatoes=m,
                        cooking_tick=cooking_tick,
                        book=self.recipe_book,
                    )

            # For each player, add a random object with prob rnd_obj_prob_thresh
            for player in start_state.players:
                p = np.random.rand()
                if p < rnd_obj_prob_thresh:
                    # Different objects have different probabilities
                    obj = np.random.choice(["dish", "onion", "soup"], p=[0.2, 0.6, 0.2])
                    n = int(np.random.randint(low=1, high=upper))
                    m = int(np.random.randint(low=0, high=upper - n))
                    if obj == "soup":
                        player.set_object(
                            SoupState.get_soup(
                                player.position,
                                num_onions=n,
                                num_tomatoes=m,
                                finished=True,
                                book=self.recipe_book,
                            )
                        )
                    else:
                        player.set_object(ObjectState(obj, player.position))
            return start_state

        return start_state_fn

    @staticmethod
    def is_terminal(state: OvercookedState) -> bool:
        """Return false because the environment, rather than the MDP, enforces the finite horizon.

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep. Accepted for interface compatibility; this
                implementation does not read it directly.

        Returns:
            bool: false because the environment, rather than the MDP, enforces the finite
                horizon.
        """
        # There is a finite horizon, handled by the environment.
        return False

    def get_state_transition(
        self,
        state: OvercookedState,
        joint_action: Tuple[Union[Tuple[int, int], str], ...],
        display_phi: bool = False,
        motion_planner: Optional[MotionPlanner] = None,
    ) -> Tuple[OvercookedState, Dict[str, Any]]:
        """Gets information about possible transitions for the action.

        Returns the next state, sparse reward and reward shaping.
        Assumes all actions are deterministic.

        NOTE: Sparse reward is given only when soups are delivered,
        shaped reward is given only for completion of subgoals
        (not soup deliveries).

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.
            joint_action (Tuple[Union[Tuple[int, int], str], ...]): One movement vector or
                interaction action per Overcooked player, in player-index order.
            display_phi (bool): Whether to enable the named diagnostic, rendering,
                recomputation, or plotting behavior. Defaults to ``False``.
            motion_planner (Optional[MotionPlanner]): Planner caching paths and costs between
                oriented grid positions. Defaults to ``None``.

        Returns:
            Tuple[OvercookedState, Dict[str, Any]]: Successor cooking state and transition
                event/reward diagnostics. The input state is copied before mutation.

        Raises:
            ValueError: The joint action does not give each player one legal action.
        """
        events_infos = {event: [False] * self.num_players for event in EVENT_TYPES}
        assert not self.is_terminal(state), (
            "Trying to find successor of a terminal state: {}".format(state)
        )

        self._check_action(state, joint_action)

        new_state = state.deepcopy()
        # Resolve interacts first
        (
            sparse_reward_by_agent,
            shaped_reward_by_agent,
        ) = self.resolve_interacts(new_state, joint_action, events_infos)
        assert new_state.player_positions == state.player_positions
        assert new_state.player_orientations == state.player_orientations

        # Resolve player movements
        self.resolve_movement(new_state, joint_action)

        # Finally, environment effects
        self.step_environment_effects(new_state)

        # Additional dense reward logic
        infos = {
            "event_infos": events_infos,
            "sparse_reward_by_agent": sparse_reward_by_agent,
            "shaped_reward_by_agent": shaped_reward_by_agent,
        }
        if display_phi:
            assert motion_planner is not None, (
                "motion planner must be defined if display_phi is true"
            )
            infos["phi_s"] = self.potential_function(state, motion_planner)
            infos["phi_s_prime"] = self.potential_function(new_state, motion_planner)
        return new_state, infos

    def resolve_interacts(
        self,
        new_state: OvercookedState,
        joint_action: Tuple[Union[Tuple[int, int], str], ...],
        events_infos: Dict[str, Any],
    ) -> Tuple[List[float], List[float]]:
        """Resolve any INTERACT actions, if present.

        Currently, if two players both interact with a terrain, we resolve player 1's interacts
        first and then player 2's, without doing anything like collision checking.

        Args:
            new_state (OvercookedState): Cooking state after the transition, rollout, or planner
                operation.
            joint_action (Tuple[Union[Tuple[int, int], str], ...]): One movement vector or
                interaction action per Overcooked player, in player-index order.
            events_infos (Dict[str, Any]): Named cooking-state, event, or configuration fields
                consumed by this operation.

        Returns:
            Sparse and shaped rewards in player order. Both can be fractional.
        """
        pot_states = self.get_pot_states(new_state)

        # We divide reward by agent to keep track of who contributed
        sparse_reward, shaped_reward = (
            [0] * self.num_players,
            [0] * self.num_players,
        )

        for player_idx, (player, action) in enumerate(zip(new_state.players, joint_action)):
            if action != Action.INTERACT:
                continue

            pos, o = player.position, player.orientation
            i_pos = Action.move_in_direction(pos, o)
            terrain_type = self.get_terrain_type_at_pos(i_pos)

            # NOTE: we always log pickup/drop before performing it, as that's
            # what assumes the logic of determining whether the pickup/drop is useful
            if terrain_type == "X":
                if player.has_object() and not new_state.has_object(i_pos):
                    obj_name = player.get_object().name
                    self.log_object_drop(
                        events_infos,
                        new_state,
                        obj_name,
                        pot_states,
                        player_idx,
                    )

                    # Drop the object on counter
                    obj = player.remove_object()
                    new_state.add_object(obj, i_pos)

                elif not player.has_object() and new_state.has_object(i_pos):
                    obj_name = new_state.get_object(i_pos).name
                    self.log_object_pickup(
                        events_infos,
                        new_state,
                        obj_name,
                        pot_states,
                        player_idx,
                    )

                    # Pick up the object from counter
                    obj = new_state.remove_object(i_pos)
                    player.set_object(obj)

            elif terrain_type == "O" and player.held_object is None:
                self.log_object_pickup(events_infos, new_state, "onion", pot_states, player_idx)

                # Onion pickup from dispenser
                obj = ObjectState("onion", pos)
                player.set_object(obj)

            elif terrain_type == "T" and player.held_object is None:
                # Tomato pickup from dispenser
                player.set_object(ObjectState("tomato", pos))

            elif terrain_type == "D" and player.held_object is None:
                self.log_object_pickup(events_infos, new_state, "dish", pot_states, player_idx)

                # Give shaped reward if pickup is useful
                if self.is_dish_pickup_useful(new_state, pot_states):
                    shaped_reward[player_idx] += self.reward_shaping_params["DISH_PICKUP_REWARD"]

                # Perform dish pickup from dispenser
                obj = ObjectState("dish", pos)
                player.set_object(obj)

            elif terrain_type == "P" and not player.has_object():
                # An interact action will only start cooking the soup if we are using the new dynamics
                if not self.old_dynamics and self.soup_to_be_cooked_at_location(new_state, i_pos):
                    soup = new_state.get_object(i_pos)
                    soup.begin_cooking()

            elif terrain_type == "P" and player.has_object():
                if player.get_object().name == "dish" and self.soup_ready_at_location(
                    new_state, i_pos
                ):
                    self.log_object_pickup(events_infos, new_state, "soup", pot_states, player_idx)

                    # Pick up soup
                    player.remove_object()  # Remove the dish
                    obj = new_state.remove_object(i_pos)  # Get soup
                    player.set_object(obj)
                    shaped_reward[player_idx] += self.reward_shaping_params["SOUP_PICKUP_REWARD"]

                elif player.get_object().name in Recipe.ALL_INGREDIENTS:
                    # Adding ingredient to soup

                    if not new_state.has_object(i_pos):
                        # The pot was empty, add soup to it
                        new_state.add_object(
                            SoupState(i_pos, ingredients=[], book=self.recipe_book)
                        )

                    # Add ingredient if possible
                    soup = new_state.get_object(i_pos)
                    if not soup.is_full:
                        old_soup = soup.deepcopy()
                        obj = player.remove_object()
                        soup.add_ingredient(obj)
                        shaped_reward[player_idx] += self.reward_shaping_params[
                            "PLACEMENT_IN_POT_REW"
                        ]

                        # Log potting
                        self.log_object_potting(
                            events_infos,
                            new_state,
                            old_soup,
                            soup,
                            obj.name,
                            player_idx,
                        )
                        if obj.name == Recipe.ONION:
                            events_infos["potting_onion"][player_idx] = True

            elif terrain_type == "S" and player.has_object():
                obj = player.get_object()
                if obj.name == "soup":
                    delivery_rew = self.deliver_soup(new_state, player, obj)
                    sparse_reward[player_idx] += delivery_rew

                    # Log soup delivery
                    events_infos["soup_delivery"][player_idx] = True

        return sparse_reward, shaped_reward

    def get_recipe_value(
        self,
        state: OvercookedState,
        recipe: Recipe,
        discounted: bool = False,
        base_recipe: Optional[Recipe] = None,
        potential_params: Dict[str, Any] = {},
    ) -> float:
        """Return the reward the player should receive for delivering this recipe

        The player receives 0 if recipe not in all_orders, receives base value * order_bonus
        if recipe is in bonus orders, and receives base value otherwise

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.
            recipe (Recipe): Canonical ingredient multiset used to look up cooking time or
                delivery value.
            discounted (bool): Whether recipe value is discounted by the estimated remaining
                task duration. Defaults to ``False``.
            base_recipe (Optional[Recipe]): Starting ingredient multiset from which larger
                recipes are constructed. Defaults to ``None``.
            potential_params (Dict[str, Any]): Planner or potential-function settings
                controlling valid goals and heuristic costs. Defaults to ``{}``.

        Returns:
            float: Recipe delivery value or potential score after the configured bonuses and
                discounts.
        """

        # Externally supplied soups also score according to the receiving layout.
        recipe = Recipe(recipe.ingredients, self.recipe_book)
        if not discounted:
            if recipe not in state.all_orders:
                return 0

            if recipe not in state.bonus_orders:
                return recipe.value

            return self.order_bonus * recipe.value
        else:
            # Calculate missing ingredients needed to complete recipe
            missing_ingredients = list(recipe.ingredients)
            prev_ingredients = list(base_recipe.ingredients) if base_recipe else []
            for ingredient in prev_ingredients:
                missing_ingredients.remove(ingredient)
            n_tomatoes = len([i for i in missing_ingredients if i == Recipe.TOMATO])
            n_onions = len([i for i in missing_ingredients if i == Recipe.ONION])

            gamma, pot_onion_steps, pot_tomato_steps = (
                potential_params["gamma"],
                potential_params["pot_onion_steps"],
                potential_params["pot_tomato_steps"],
            )

            return (
                gamma**recipe.time
                * gamma ** (pot_onion_steps * n_onions)
                * gamma ** (pot_tomato_steps * n_tomatoes)
                * self.get_recipe_value(state, recipe, discounted=False)
            )

    def deliver_soup(self, state: OvercookedState, player: PlayerState, soup: SoupState) -> float:
        """Deliver the soup, and get reward if there is no order list
        or if the type of the delivered soup matches the next order.

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.
            player (PlayerState): Selected player state, including position, orientation, and
                any held object.
            soup (SoupState): Soup object containing ingredients, cooking progress, and
                readiness state.

        Returns:
            float: Recipe delivery value or potential score after the configured bonuses and
                discounts.
        """
        assert soup.name == "soup", "Tried to deliver something that wasn't soup"
        assert soup.is_ready, "Tried to deliever soup that isn't ready"
        player.remove_object()

        return self.get_recipe_value(state, soup.recipe)

    def resolve_movement(
        self, state: OvercookedState, joint_action: Tuple[Union[Tuple[int, int], str], ...]
    ) -> None:
        """Resolve player movement and deal with possible collisions

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.
            joint_action (Tuple[Union[Tuple[int, int], str], ...]): One movement vector or
                interaction action per Overcooked player, in player-index order.

        Returns:
            None: No value is returned.
        """
        (
            new_positions,
            new_orientations,
        ) = self.compute_new_positions_and_orientations(state.players, joint_action)
        for player_state, new_pos, new_o in zip(state.players, new_positions, new_orientations):
            player_state.update_pos_and_or(new_pos, new_o)

    def compute_new_positions_and_orientations(
        self,
        old_player_states: Sequence[PlayerState],
        joint_action: Tuple[Union[Tuple[int, int], str], ...],
    ) -> Tuple[Sequence[Tuple[int, int]], Tuple[Tuple[int, int], ...]]:
        """Compute new positions and orientations ignoring collisions

        Args:
            old_player_states (Sequence[PlayerState]): Player states before resolving the
                simultaneous movement or interaction.
            joint_action (Tuple[Union[Tuple[int, int], str], ...]): One movement vector or
                interaction action per Overcooked player, in player-index order.

        Returns:
            Tuple[Sequence[Tuple[int, int]], Tuple[Tuple[int, int], ...]]: Collision-resolved
                player positions followed by their updated orientations, each in player order.
        """
        new_positions, new_orientations = list(
            zip(
                *[
                    self._move_if_direction(p.position, p.orientation, a)
                    for p, a in zip(old_player_states, joint_action)
                ]
            )
        )
        old_positions = tuple(p.position for p in old_player_states)
        new_positions = self._handle_collisions(old_positions, new_positions)
        return new_positions, new_orientations

    def is_transition_collision(
        self, old_positions: Sequence[Tuple[int, int]], new_positions: Sequence[Tuple[int, int]]
    ) -> bool:
        """Detect overlapping destination cells or two players swapping positions in one move.

        Args:
            old_positions (Sequence[Tuple[int, int]]): Player grid positions in player-index
                order.
            new_positions (Sequence[Tuple[int, int]]): Player grid positions in player-index
                order.

        Returns:
            bool: Detect overlapping destination cells or two players swapping positions in one
                move.
        """
        # Checking for any players ending in the same square
        # Check proposed positions together before committing movement. Both a
        # shared destination and a direct position swap count as collisions.
        if self.is_joint_position_collision(new_positions):
            return True
        # Check if any two players crossed paths
        for idx0, idx1 in itertools.combinations(range(self.num_players), 2):
            p1_old, p2_old = old_positions[idx0], old_positions[idx1]
            p1_new, p2_new = new_positions[idx0], new_positions[idx1]
            if p1_new == p2_old and p1_old == p2_new:
                return True
        return False

    @staticmethod
    def is_joint_position_collision(joint_position: Tuple[Tuple[int, int], ...]) -> bool:
        """Return whether any two players occupy the same destination cell.

        Args:
            joint_position (Tuple[Tuple[int, int], ...]): Simultaneous player positions used by
                the joint motion planner.

        Returns:
            bool: whether any two players occupy the same destination cell.
        """
        return any(pos0 == pos1 for pos0, pos1 in itertools.combinations(joint_position, 2))

    def step_environment_effects(self, state: OvercookedState) -> None:
        """Advance the timestep and cooking clocks after player actions.

        Legacy dynamics automatically start full three-ingredient pots; active soups then cook
        for one tick.

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.

        Returns:
            None: No value is returned.
        """
        # Cooking advances after interaction and movement resolution. Keep this
        # ordering aligned with the transition function's reward/event bookkeeping.
        state.timestep += 1
        for obj in state.objects.values():
            if obj.name == "soup":
                # automatically starts cooking when the pot has 3 ingredients
                if self.old_dynamics and (
                    not obj.is_cooking and not obj.is_ready and obj.is_full
                ):
                    obj.begin_cooking()
                if obj.is_cooking:
                    obj.cook()

    def _handle_collisions(
        self, old_positions: Sequence[Tuple[int, int]], new_positions: Sequence[Tuple[int, int]]
    ) -> Sequence[Tuple[int, int]]:
        """If agents collide, they stay at their old locations

        Args:
            old_positions (Sequence[Tuple[int, int]]): Player grid positions in player-index
                order.
            new_positions (Sequence[Tuple[int, int]]): Player grid positions in player-index
                order.

        Returns:
            Sequence[Tuple[int, int]]: Player grid positions in player-index order.
        """
        if self.is_transition_collision(old_positions, new_positions):
            return old_positions
        return new_positions

    def _get_terrain_type_pos_dict(self) -> Dict[str, List[Tuple[int, int]]]:
        """Index terrain cells by feature type using (x, y) positions.

        Returns:
            Dict[str, List[Tuple[int, int]]]: Grid positions grouped by terrain symbol,
                cooking-state category, or counter object name.
        """
        pos_dict = defaultdict(list)
        for y, terrain_row in enumerate(self.terrain_mtx):
            for x, terrain_type in enumerate(terrain_row):
                pos_dict[terrain_type].append((x, y))
        return pos_dict

    def _move_if_direction(
        self,
        position: Tuple[int, int],
        orientation: Tuple[int, int],
        action: Union[Tuple[int, int], str],
    ) -> Union[
        Tuple[Tuple[int, int], Tuple[int, int]],
        Tuple[Tuple[int, int], Union[Tuple[int, int], str]],
        Tuple[Any, Union[Tuple[int, int], str]],
    ]:
        """Returns position and orientation that would
        be obtained after executing action

        Args:
            position (Tuple[int, int]): Grid coordinate in the ordering used by this
                environment; movement and collision checks use the same ordering.
            orientation (Tuple[int, int]): Cardinal orientation vector indicating the direction
                the player faces.
            action (Union[Tuple[int, int], str]): Movement vector or the interaction action in
                the Overcooked action vocabulary.

        Returns:
            Union[Tuple[Tuple[int, int], Tuple[int, int]], Tuple[Tuple[int, int], Union[Tuple[int, int], str]], Tuple[Any, Union[Tuple[int, int], str]]]: Tuple
                containing ``new_pos``, ``new_orientation`` in that order.
        """
        if action not in Action.MOTION_ACTIONS:
            return position, orientation
        new_pos = Action.move_in_direction(position, action)
        new_orientation = orientation if action == Action.STAY else action
        if new_pos not in self.get_valid_player_positions():
            return position, new_orientation
        return new_pos, new_orientation

    #######################
    # LAYOUT / STATE INFO #
    #######################

    def get_valid_player_positions(self) -> List[Tuple[int, int]]:
        """Return walkable floor-cell coordinates.

        Returns:
            List[Tuple[int, int]]: Grid locations satisfying the requested terrain, occupancy,
                or cooking-state condition.
        """
        return self.terrain_pos_dict[" "]

    def get_valid_joint_player_positions(self) -> List[Any]:
        """Returns all valid tuples of the form (p0_pos, p1_pos, p2_pos, ...)

        Returns:
            List[Any]: Returns all valid tuples of the form (p0_pos, p1_pos, p2_pos, ...)
        """
        valid_positions = self.get_valid_player_positions()
        all_joint_positions = list(itertools.product(valid_positions, repeat=self.num_players))
        valid_joint_positions = [
            j_pos for j_pos in all_joint_positions if not self.is_joint_position_collision(j_pos)
        ]
        return valid_joint_positions

    def get_valid_player_positions_and_orientations(self) -> List[Any]:
        """Enumerate all walkable positions paired with each cardinal facing direction.

        Returns:
            List[Any]: Enumerate all walkable positions paired with each cardinal facing
                direction.
        """
        valid_states = []
        for pos in self.get_valid_player_positions():
            valid_states.extend([(pos, d) for d in Direction.ALL_DIRECTIONS])
        return valid_states

    def get_valid_joint_player_positions_and_orientations(self) -> List[Any]:
        """All joint player position and orientation pairs that are not
        overlapping and on empty terrain.

        Returns:
            List[Any]: All joint player position and orientation pairs that are not overlapping
                and on empty terrain.
        """
        valid_player_states = self.get_valid_player_positions_and_orientations()

        valid_joint_player_states = []
        for players_pos_and_orientations in itertools.product(
            valid_player_states, repeat=self.num_players
        ):
            joint_position = [
                plyer_pos_and_or[0] for plyer_pos_and_or in players_pos_and_orientations
            ]
            if not self.is_joint_position_collision(joint_position):
                valid_joint_player_states.append(players_pos_and_orientations)

        return valid_joint_player_states

    def get_adjacent_features(self, player: PlayerState) -> List[Any]:
        """Return neighboring cell coordinates and terrain types in cardinal-direction order.

        Args:
            player (PlayerState): Selected player state, including position, orientation, and
                any held object.

        Returns:
            List[Any]: neighboring cell coordinates and terrain types in cardinal-direction
                order.
        """
        adj_feats = []
        pos = player.position
        for d in Direction.ALL_DIRECTIONS:
            adj_pos = Action.move_in_direction(pos, d)
            adj_feats.append((adj_pos, self.get_terrain_type_at_pos(adj_pos)))
        return adj_feats

    def get_terrain_type_at_pos(self, pos: Tuple[int, int]) -> str:
        """Read terrain at Cartesian (x, y) using row-major matrix indexing.

        Args:
            pos (Tuple[int, int]): Grid coordinate in the ordering used by this environment;
                movement and collision checks use the same ordering.

        Returns:
            str: Terrain character at the requested (x, y) coordinate.
        """
        x, y = pos
        return self.terrain_mtx[y][x]

    def get_dish_dispenser_locations(self) -> List[Tuple[int, int]]:
        """Return the layout's dish dispenser cell coordinates.

        Returns:
            List[Tuple[int, int]]: Grid locations satisfying the requested terrain, occupancy,
                or cooking-state condition.
        """
        return list(self.terrain_pos_dict["D"])

    def get_onion_dispenser_locations(self) -> List[Tuple[int, int]]:
        """Return the layout's onion dispenser cell coordinates.

        Returns:
            List[Tuple[int, int]]: Grid locations satisfying the requested terrain, occupancy,
                or cooking-state condition.
        """
        return list(self.terrain_pos_dict["O"])

    def get_tomato_dispenser_locations(self) -> List[Tuple[int, int]]:
        """Return the layout's tomato dispenser cell coordinates.

        Returns:
            List[Tuple[int, int]]: Grid locations satisfying the requested terrain, occupancy,
                or cooking-state condition.
        """
        return list(self.terrain_pos_dict["T"])

    def get_serving_locations(self) -> List[Tuple[int, int]]:
        """Return the layout's serving cell coordinates.

        Returns:
            List[Tuple[int, int]]: Grid locations satisfying the requested terrain, occupancy,
                or cooking-state condition.
        """
        return list(self.terrain_pos_dict["S"])

    def get_pot_locations(self) -> List[Tuple[int, int]]:
        """Return the layout's pot cell coordinates.

        Returns:
            List[Tuple[int, int]]: Grid locations satisfying the requested terrain, occupancy,
                or cooking-state condition.
        """
        return list(self.terrain_pos_dict["P"])

    def get_counter_locations(self) -> List[Tuple[int, int]]:
        """Return the layout's counter cell coordinates.

        Returns:
            List[Tuple[int, int]]: Grid locations satisfying the requested terrain, occupancy,
                or cooking-state condition.
        """
        return list(self.terrain_pos_dict["X"])

    @property
    def num_pots(self) -> int:
        """Return the number of pot cells in the layout.

        Returns:
            int: the number of pot cells in the layout.
        """
        return len(self.get_pot_locations())

    def get_pot_states(self, state: OvercookedState) -> Dict[str, List[Tuple[int, int]]]:
        """Returns dict with structure:
        {
         empty: [positions of empty pots]
        'x_items': [soup objects with x items that have yet to start cooking],
        'cooking': [soup objs that are cooking but not ready]
        'ready': [ready soup objs],
        }
        NOTE: all returned pots are just pot positions

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.

        Returns:
            Dict[str, List[Tuple[int, int]]]: Grid positions grouped by terrain symbol,
                cooking-state category, or counter object name.
        """
        pots_states_dict = defaultdict(list)

        for pot_pos in self.get_pot_locations():
            if not state.has_object(pot_pos):
                pots_states_dict["empty"].append(pot_pos)
            else:
                soup = state.get_object(pot_pos)
                assert soup.name == "soup", (
                    "soup at " + pot_pos + " is not a soup but a " + soup.name
                )
                if soup.is_ready:
                    pots_states_dict["ready"].append(pot_pos)
                elif soup.is_cooking:
                    pots_states_dict["cooking"].append(pot_pos)
                else:
                    num_ingredients = len(soup.ingredients)
                    pots_states_dict["{}_items".format(num_ingredients)].append(pot_pos)

        return pots_states_dict

    def get_counter_objects_dict(
        self, state: OvercookedState, counter_subset: Optional[Sequence[Tuple[int, int]]] = None
    ) -> Dict[str, List[Tuple[int, int]]]:
        """Returns a dictionary of pos:objects on counters by type

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.
            counter_subset (Optional[Sequence[Tuple[int, int]]]): Grid locations included in the
                candidate interaction or counter set. Defaults to ``None``.

        Returns:
            Dict[str, List[Tuple[int, int]]]: Grid positions grouped by terrain symbol,
                cooking-state category, or counter object name.
        """
        counters_considered = (
            self.terrain_pos_dict["X"] if counter_subset is None else counter_subset
        )
        counter_objects_dict = defaultdict(list)
        for obj in state.objects.values():
            if obj.position in counters_considered:
                counter_objects_dict[obj.name].append(obj.position)
        return counter_objects_dict

    def get_empty_counter_locations(self, state: OvercookedState) -> List[Tuple[int, int]]:
        """Return counter cells that currently contain no object.

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.

        Returns:
            List[Tuple[int, int]]: Grid locations satisfying the requested terrain, occupancy,
                or cooking-state condition.
        """
        counter_locations = self.get_counter_locations()
        return [pos for pos in counter_locations if not state.has_object(pos)]

    @staticmethod
    def get_empty_pots(pot_states: Dict[str, Any]) -> List[Tuple[int, int]]:
        """Returns pots that have 0 items in them

        Args:
            pot_states (Dict[str, Any]): Feature-location or object-state lookup used to select
                feasible cooking and interaction goals.

        Returns:
            List[Tuple[int, int]]: Grid locations satisfying the requested terrain, occupancy,
                or cooking-state condition.
        """
        return pot_states["empty"]

    def get_non_empty_pots(self, pot_states: Dict[str, Any]) -> List[Tuple[int, int]]:
        """Combine full/cooking/ready pots and partially filled idle pots.

        Args:
            pot_states (Dict[str, Any]): Feature-location or object-state lookup used to select
                feasible cooking and interaction goals.

        Returns:
            List[Tuple[int, int]]: Grid locations satisfying the requested terrain, occupancy,
                or cooking-state condition.
        """
        return self.get_full_pots(pot_states) + self.get_partially_full_pots(pot_states)

    @staticmethod
    def get_ready_pots(pot_states: Dict[str, Any]) -> List[Tuple[int, int]]:
        """Return positions classified as ready-to-serve pots.

        Args:
            pot_states (Dict[str, Any]): Feature-location or object-state lookup used to select
                feasible cooking and interaction goals.

        Returns:
            List[Tuple[int, int]]: Grid locations satisfying the requested terrain, occupancy,
                or cooking-state condition.
        """
        return pot_states["ready"]

    @staticmethod
    def get_cooking_pots(pot_states: Dict[str, Any]) -> List[Tuple[int, int]]:
        """Return positions classified as actively cooking pots.

        Args:
            pot_states (Dict[str, Any]): Feature-location or object-state lookup used to select
                feasible cooking and interaction goals.

        Returns:
            List[Tuple[int, int]]: Grid locations satisfying the requested terrain, occupancy,
                or cooking-state condition.
        """
        return pot_states["cooking"]

    def get_full_but_not_cooking_pots(
        self,
        pot_states: Dict[str, Any],
    ) -> List[Tuple[int, int]]:
        """Return idle pots containing the maximum allowed number of ingredients.

        Args:
            pot_states (Dict[str, Any]): Feature-location or object-state lookup used to select
                feasible cooking and interaction goals.

        Returns:
            List[Tuple[int, int]]: Grid locations satisfying the requested terrain, occupancy,
                or cooking-state condition.
        """
        return pot_states["{}_items".format(self.recipe_book.limit)]

    def get_full_pots(self, pot_states: Dict[str, Any]) -> List[Tuple[int, int]]:
        """Combine actively cooking, ready, and fully filled idle pot locations.

        Args:
            pot_states (Dict[str, Any]): Feature-location or object-state lookup used to select
                feasible cooking and interaction goals.

        Returns:
            List[Tuple[int, int]]: Grid locations satisfying the requested terrain, occupancy,
                or cooking-state condition.
        """
        return (
            self.get_cooking_pots(pot_states)
            + self.get_ready_pots(pot_states)
            + self.get_full_but_not_cooking_pots(pot_states)
        )

    def get_partially_full_pots(self, pot_states: Dict[str, Any]) -> List[Tuple[int, int]]:
        """Combine idle pot locations with a positive ingredient count below capacity.

        Args:
            pot_states (Dict[str, Any]): Feature-location or object-state lookup used to select
                feasible cooking and interaction goals.

        Returns:
            List[Tuple[int, int]]: Grid locations satisfying the requested terrain, occupancy,
                or cooking-state condition.
        """
        return list(
            set().union(
                *[pot_states["{}_items".format(i)] for i in range(1, self.recipe_book.limit)]
            )
        )

    @staticmethod
    def soup_ready_at_location(state: OvercookedState, pos: Tuple[int, int]) -> bool:
        """Return whether a pot location holds a ready soup.

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.
            pos (Tuple[int, int]): Grid coordinate in the ordering used by this environment;
                movement and collision checks use the same ordering.

        Returns:
            bool: whether a pot location holds a ready soup.
        """
        if not state.has_object(pos):
            return False
        obj = state.get_object(pos)
        assert obj.name == "soup", "Object in pot was not soup"
        return obj.is_ready

    @staticmethod
    def soup_to_be_cooked_at_location(state: OvercookedState, pos: Tuple[int, int]) -> bool:
        """Return whether the location holds a nonempty soup that has not started cooking.

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.
            pos (Tuple[int, int]): Grid coordinate in the ordering used by this environment;
                movement and collision checks use the same ordering.

        Returns:
            bool: whether the location holds a nonempty soup that has not started cooking.
        """
        if not state.has_object(pos):
            return False
        obj = state.get_object(pos)
        return (
            obj.name == "soup"
            and not obj.is_cooking
            and not obj.is_ready
            and len(obj.ingredients) > 0
        )

    def _check_valid_state(self, state: OvercookedState) -> None:
        """Checks that the state is valid.

        Conditions checked:
        - Players are on free spaces, not terrain
        - Held objects have the same position as the player holding them
        - Non-held objects are on terrain
        - No two players or non-held objects occupy the same position
        - Objects have a valid state (eg. no pot with 4 onions)

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.

        Returns:
            None: No value is returned.
        """
        all_objects = list(state.objects.values())
        for player_state in state.players:
            # Check that players are not on terrain
            pos = player_state.position
            assert pos in self.get_valid_player_positions()

            # Check that held objects have the same position
            if player_state.held_object is not None:
                all_objects.append(player_state.held_object)
                assert player_state.held_object.position == player_state.position

        for obj_pos, obj_state in state.objects.items():
            # Check that the hash key position agrees with the position stored
            # in the object state
            assert obj_state.position == obj_pos
            # Check that non-held objects are on terrain
            assert self.get_terrain_type_at_pos(obj_pos) != " "

        # Check that players and non-held objects don't overlap
        all_pos = [player_state.position for player_state in state.players]
        all_pos += [obj_state.position for obj_state in state.objects.values()]
        assert len(all_pos) == len(set(all_pos)), "Overlapping players or objects"

        # Check that objects have a valid state
        for obj_state in all_objects:
            assert obj_state.is_valid()

    def find_free_counters_valid_for_both_players(
        self, state: OvercookedState, mlam: MediumLevelActionManager
    ) -> List[Tuple[int, int]]:
        """Finds all empty counter locations that are accessible to both players

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.
            mlam (MediumLevelActionManager): Precomputed manager mapping cooking tasks to
                feasible motion goals.

        Returns:
            List[Tuple[int, int]]: Grid locations satisfying the requested terrain, occupancy,
                or cooking-state condition.
        """
        one_player, other_player = state.players
        free_counters = self.get_empty_counter_locations(state)
        free_counters_valid_for_both = []
        for free_counter in free_counters:
            goals = mlam.motion_planner.motion_goals_for_pos[free_counter]
            if any(
                [
                    mlam.motion_planner.is_valid_motion_start_goal_pair(one_player.pos_and_or, goal)
                    for goal in goals
                ]
            ) and any(
                [
                    mlam.motion_planner.is_valid_motion_start_goal_pair(
                        other_player.pos_and_or, goal
                    )
                    for goal in goals
                ]
            ):
                free_counters_valid_for_both.append(free_counter)
        return free_counters_valid_for_both

    def _get_optimal_possible_recipe(
        self,
        state: OvercookedState,
        recipe: Recipe,
        discounted: bool,
        potential_params: Dict[str, Any],
        return_value: bool,
    ) -> Union[Recipe, Tuple[Recipe, float]]:
        """Traverse the recipe-space graph using DFS to find the best possible recipe that can be made
        from the current recipe

        Because we can't have empty recipes, we handle the case by letting recipe==None be a stand-in for empty recipe

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.
            recipe (Recipe): Canonical ingredient multiset used to look up cooking time or
                delivery value.
            discounted (bool): Whether recipe value is discounted by the estimated remaining
                task duration.
            potential_params (Dict[str, Any]): Planner or potential-function settings
                controlling valid goals and heuristic costs.
            return_value (bool): Whether to include the evaluated recipe value together with the
                selected recipe.

        Returns:
            Union[Recipe, Tuple[Recipe, float]]: Best reachable recipe, or (recipe, value) when
                return_value is true.
        """
        start_recipe = recipe
        visited = set()
        stack = []
        best_recipe = recipe
        best_value = 0
        if not recipe:
            for ingredient in Recipe.ALL_INGREDIENTS:
                stack.append(Recipe([ingredient], self.recipe_book))
        else:
            stack.append(recipe)

        while stack:
            curr_recipe = stack.pop()
            if curr_recipe not in visited:
                visited.add(curr_recipe)
                curr_value = self.get_recipe_value(
                    state,
                    curr_recipe,
                    base_recipe=start_recipe,
                    discounted=discounted,
                    potential_params=potential_params,
                )
                if curr_value > best_value:
                    best_value, best_recipe = curr_value, curr_recipe

                for neighbor in curr_recipe.neighbors():
                    if neighbor not in visited:
                        stack.append(neighbor)

        if return_value:
            return best_recipe, best_value
        return best_recipe

    def get_optimal_possible_recipe(
        self,
        state: OvercookedState,
        recipe: Recipe,
        discounted: bool = False,
        potential_params: Dict[str, Any] = {},
        return_value: bool = False,
    ) -> Union[Recipe, Tuple[Recipe, float]]:
        """Return the best possible recipe that can be made starting with ingredients in `recipe`
        Uses self._optimal_possible_recipe as a cache to avoid re-computing. This only works because
        the recipe values are currently static (i.e., bonus_orders don't change). Would need to have cache
        flushed if order dynamics are introduced

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.
            recipe (Recipe): Canonical ingredient multiset used to look up cooking time or
                delivery value.
            discounted (bool): Whether recipe value is discounted by the estimated remaining
                task duration. Defaults to ``False``.
            potential_params (Dict[str, Any]): Planner or potential-function settings
                controlling valid goals and heuristic costs. Defaults to ``{}``.
            return_value (bool): Whether to include the evaluated recipe value together with the
                selected recipe. Defaults to ``False``.

        Returns:
            Union[Recipe, Tuple[Recipe, float]]: Best reachable recipe, or (recipe, value) when
                return_value is true.
        """
        cache_valid = not discounted or self._prev_potential_params == potential_params
        if not cache_valid:
            if discounted:
                self._opt_recipe_discount_cache = {}
            else:
                self._opt_recipe_cache = {}

        if discounted:
            cache = self._opt_recipe_discount_cache
            self._prev_potential_params = potential_params
        else:
            cache = self._opt_recipe_cache

        if recipe not in cache:
            # Compute the best recipe now and store in cache for later use
            opt_recipe, value = self._get_optimal_possible_recipe(
                state,
                recipe,
                discounted=discounted,
                potential_params=potential_params,
                return_value=True,
            )
            cache[recipe] = (opt_recipe, value)

        # Return the best recipe (and value) from cache
        if return_value:
            return cache[recipe]
        return cache[recipe][0]

    @staticmethod
    def _assert_valid_grid(grid: Sequence[Sequence[str]]) -> None:
        """Raises an AssertionError if the grid is invalid.

        grid:  A sequence of sequences of spaces, representing a grid of a
        certain height and width. grid[y][x] is the space at row y and column
        x. A space must be either 'X' (representing a counter), ' ' (an empty
        space), 'O' (onion supply), 'P' (pot), 'D' (dish supply), 'S' (serving
        location), '1' (player 1) and '2' (player 2).

        Args:
            grid (Sequence[Sequence[str]]): Procedural grid object or row-major terrain cells
                used to construct and render the cooking layout.

        Returns:
            None: No value is returned.
        """
        height = len(grid)
        width = len(grid[0])

        # Make sure the grid is not ragged
        assert all(len(row) == width for row in grid), "Ragged grid"

        # Borders must not be free spaces
        def is_not_free(c: str) -> bool:
            """Check whether a layout cell is not walkable floor.

            Args:
                c (str): Single terrain character checked for walkable floor.

            Returns:
                bool: Check whether a layout cell is not walkable floor.
            """
            return c in "XOPDST"

        for y in range(height):
            assert is_not_free(grid[y][0]), "Left border must not be free"
            assert is_not_free(grid[y][-1]), "Right border must not be free"
        for x in range(width):
            assert is_not_free(grid[0][x]), "Top border must not be free"
            assert is_not_free(grid[-1][x]), "Bottom border must not be free"

        all_elements = [element for row in grid for element in row]
        digits = ["1", "2", "3", "4", "5", "6", "7", "8", "9"]
        layout_digits = [e for e in all_elements if e in digits]
        num_players = len(layout_digits)
        assert num_players > 0, "No players (digits) in grid"
        layout_digits = list(sorted(map(int, layout_digits)))
        assert layout_digits == list(range(1, num_players + 1)), "Some players were missing"

        assert all(c in "XOPDST123456789 " for c in all_elements), "Invalid character in grid"
        assert all_elements.count("1") == 1, "'1' must be present exactly once"
        assert all_elements.count("D") >= 1, "'D' must be present at least once"
        assert all_elements.count("S") >= 1, "'S' must be present at least once"
        assert all_elements.count("P") >= 1, "'P' must be present at least once"
        assert all_elements.count("O") >= 1 or all_elements.count("T") >= 1, (
            "'O' or 'T' must be present at least once"
        )

    ################################
    # EVENT LOGGING HELPER METHODS #
    ################################

    def log_object_potting(
        self,
        events_infos: Dict[str, Any],
        state: OvercookedState,
        old_soup: SoupState,
        new_soup: SoupState,
        obj_name: str,
        player_index: int,
    ) -> None:
        """The player added an ingredient to a pot

        Args:
            events_infos (Dict[str, Any]): Named cooking-state, event, or configuration fields
                consumed by this operation.
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.
            old_soup (SoupState): Soup state before the interaction or cooking tick.
            new_soup (SoupState): Soup state after the interaction or cooking tick.
            obj_name (str): Named layout, object, ingredient state, or sprite variant selected
                by this operation.
            player_index (int): Zero-based index identifying the selected agent or player.

        Returns:
            None: No value is returned.
        """
        obj_pickup_key = "potting_" + obj_name
        if obj_pickup_key not in events_infos:
            raise ValueError("Unknown event {}".format(obj_pickup_key))
        events_infos[obj_pickup_key][player_index] = True

        POTTING_FNS = {
            "optimal": self.is_potting_optimal,
            "catastrophic": self.is_potting_catastrophic,
            "viable": self.is_potting_viable,
            "useless": self.is_potting_useless,
        }

        for outcome, outcome_fn in POTTING_FNS.items():
            if outcome_fn(state, old_soup, new_soup):
                potting_key = "{}_{}_potting".format(outcome, obj_name)
                events_infos[potting_key][player_index] = True

    def log_object_pickup(
        self,
        events_infos: Dict[str, Any],
        state: OvercookedState,
        obj_name: str,
        pot_states: Dict[str, Any],
        player_index: int,
    ) -> None:
        """Player picked an object up from a counter or a dispenser

        Args:
            events_infos (Dict[str, Any]): Named cooking-state, event, or configuration fields
                consumed by this operation.
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.
            obj_name (str): Named layout, object, ingredient state, or sprite variant selected
                by this operation.
            pot_states (Dict[str, Any]): Feature-location or object-state lookup used to select
                feasible cooking and interaction goals.
            player_index (int): Zero-based index identifying the selected agent or player.

        Returns:
            None: No value is returned.
        """
        obj_pickup_key = obj_name + "_pickup"
        if obj_pickup_key not in events_infos:
            raise ValueError("Unknown event {}".format(obj_pickup_key))
        events_infos[obj_pickup_key][player_index] = True

        USEFUL_PICKUP_FNS = {
            "tomato": self.is_ingredient_pickup_useful,
            "onion": self.is_ingredient_pickup_useful,
            "dish": self.is_dish_pickup_useful,
        }
        if obj_name in USEFUL_PICKUP_FNS:
            if USEFUL_PICKUP_FNS[obj_name](state, pot_states, player_index):
                obj_useful_key = "useful_" + obj_name + "_pickup"
                events_infos[obj_useful_key][player_index] = True

    def log_object_drop(
        self,
        events_infos: Dict[str, Any],
        state: OvercookedState,
        obj_name: str,
        pot_states: Dict[str, Any],
        player_index: int,
    ) -> None:
        """The player dropped the object on a counter

        Args:
            events_infos (Dict[str, Any]): Named cooking-state, event, or configuration fields
                consumed by this operation.
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.
            obj_name (str): Named layout, object, ingredient state, or sprite variant selected
                by this operation.
            pot_states (Dict[str, Any]): Feature-location or object-state lookup used to select
                feasible cooking and interaction goals.
            player_index (int): Zero-based index identifying the selected agent or player.

        Returns:
            None: No value is returned.
        """
        obj_drop_key = obj_name + "_drop"
        if obj_drop_key not in events_infos:
            raise ValueError("Unknown event {}".format(obj_drop_key))
        events_infos[obj_drop_key][player_index] = True

        USEFUL_DROP_FNS = {
            "tomato": self.is_ingredient_drop_useful,
            "onion": self.is_ingredient_drop_useful,
            "dish": self.is_dish_drop_useful,
        }
        if obj_name in USEFUL_DROP_FNS:
            if USEFUL_DROP_FNS[obj_name](state, pot_states, player_index):
                obj_useful_key = "useful_" + obj_name + "_drop"
                events_infos[obj_useful_key][player_index] = True

    def is_dish_pickup_useful(
        self, state: OvercookedState, pot_states: Dict[str, Any], player_index: Optional[int] = None
    ) -> bool:
        """NOTE: this only works if self.num_players == 2
        Useful if:
        - Pot is ready/cooking and there is no player with a dish                       - 2 pots are ready/cooking and there is one player with a dish          | -> number of dishes in players hands < number of ready/cooking/partially full soups
        - Partially full pot is ok if the other player is on course to fill it  /

        We also want to prevent picking up and dropping dishes, so add the condition
        that there must be no dishes on counters

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.
            pot_states (Dict[str, Any]): Feature-location or object-state lookup used to select
                feasible cooking and interaction goals.
            player_index (Optional[int]): Zero-based index identifying the selected agent or
                player. Defaults to ``None``. Accepted for interface compatibility; this
                implementation does not read it directly.

        Returns:
            bool: NOTE: this only works if self.num_players == 2 Useful if: - Pot is
                ready/cooking and there is no player with a dish                       - 2 pots
                are ready/cooking and there is one player with a dish          | -> number of
                dishes in players hands < number of ready/cooking/partially full soups  -
                Partially full pot is ok if the other player is on course to fill it  /
        """
        if self.num_players != 2:
            return False

        # This next line is to prevent reward hacking (this logic is also used by reward shaping)
        dishes_on_counters = self.get_counter_objects_dict(state)["dish"]
        no_dishes_on_counters = len(dishes_on_counters) == 0

        num_player_dishes = len(state.player_objects_by_type["dish"])
        non_empty_pots = len(
            self.get_ready_pots(pot_states)
            + self.get_cooking_pots(pot_states)
            + self.get_partially_full_pots(pot_states)
        )
        return no_dishes_on_counters and num_player_dishes < non_empty_pots

    def is_dish_drop_useful(
        self, state: OvercookedState, pot_states: Dict[str, Any], player_index: int
    ) -> bool:
        """NOTE: this only works if self.num_players == 2
        Useful if:
        - Onion is necessary (all pots are non-full)
        - Nobody is holding onions

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.
            pot_states (Dict[str, Any]): Feature-location or object-state lookup used to select
                feasible cooking and interaction goals.
            player_index (int): Zero-based index identifying the selected agent or player.

        Returns:
            bool: NOTE: this only works if self.num_players == 2 Useful if: - Onion is necessary
                (all pots are non-full) - Nobody is holding onions
        """
        if self.num_players != 2:
            return False
        all_non_full = len(self.get_full_pots(pot_states)) == 0
        other_player = state.players[1 - player_index]
        other_player_holding_onion = (
            other_player.has_object() and other_player.get_object().name == "onion"
        )
        return all_non_full and not other_player_holding_onion

    def is_ingredient_pickup_useful(
        self, state: OvercookedState, pot_states: Dict[str, Any], player_index: int
    ) -> bool:
        """NOTE: this only works if self.num_players == 2
        Always useful unless:
        - All pots are full & the other agent is not holding a dish

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.
            pot_states (Dict[str, Any]): Feature-location or object-state lookup used to select
                feasible cooking and interaction goals.
            player_index (int): Zero-based index identifying the selected agent or player.

        Returns:
            bool: NOTE: this only works if self.num_players == 2 Always useful unless: - All
                pots are full & the other agent is not holding a dish
        """
        if self.num_players != 2:
            return False
        all_pots_full = self.num_pots == len(self.get_full_pots(pot_states))
        other_player = state.players[1 - player_index]
        other_player_has_dish = (
            other_player.has_object() and other_player.get_object().name == "dish"
        )
        return not (all_pots_full and not other_player_has_dish)

    def is_ingredient_drop_useful(
        self, state: OvercookedState, pot_states: Dict[str, Any], player_index: int
    ) -> bool:
        """NOTE: this only works if self.num_players == 2
        Useful if:
        - Dish is necessary (all pots are full)
        - Nobody is holding a dish

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.
            pot_states (Dict[str, Any]): Feature-location or object-state lookup used to select
                feasible cooking and interaction goals.
            player_index (int): Zero-based index identifying the selected agent or player.

        Returns:
            bool: NOTE: this only works if self.num_players == 2 Useful if: - Dish is necessary
                (all pots are full) - Nobody is holding a dish
        """
        if self.num_players != 2:
            return False
        all_pots_full = len(self.get_full_pots(pot_states)) == self.num_pots
        other_player = state.players[1 - player_index]
        other_player_holding_dish = (
            other_player.has_object() and other_player.get_object().name == "dish"
        )
        return all_pots_full and not other_player_holding_dish

    def is_potting_optimal(
        self, state: OvercookedState, old_soup: SoupState, new_soup: SoupState
    ) -> bool:
        """True if the highest valued soup possible is the same before and after the potting

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.
            old_soup (SoupState): Soup state before the interaction or cooking tick.
            new_soup (SoupState): Soup state after the interaction or cooking tick.

        Returns:
            bool: True if the highest valued soup possible is the same before and after the
                potting
        """
        old_recipe = (
            Recipe(old_soup.ingredients, self.recipe_book) if old_soup.ingredients else None
        )
        new_recipe = Recipe(new_soup.ingredients, self.recipe_book)
        old_val = self.get_recipe_value(state, self.get_optimal_possible_recipe(state, old_recipe))
        new_val = self.get_recipe_value(state, self.get_optimal_possible_recipe(state, new_recipe))
        return old_val == new_val

    def is_potting_viable(
        self, state: OvercookedState, old_soup: SoupState, new_soup: SoupState
    ) -> bool:
        """True if there exists a non-zero reward soup possible from new ingredients

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.
            old_soup (SoupState): Soup state before the interaction or cooking tick. Accepted
                for interface compatibility; this implementation does not read it directly.
            new_soup (SoupState): Soup state after the interaction or cooking tick.

        Returns:
            bool: True if there exists a non-zero reward soup possible from new ingredients
        """
        new_recipe = Recipe(new_soup.ingredients, self.recipe_book)
        new_val = self.get_recipe_value(state, self.get_optimal_possible_recipe(state, new_recipe))
        return new_val > 0

    def is_potting_catastrophic(
        self, state: OvercookedState, old_soup: SoupState, new_soup: SoupState
    ) -> bool:
        """True if no non-zero reward soup is possible from new ingredients

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.
            old_soup (SoupState): Soup state before the interaction or cooking tick.
            new_soup (SoupState): Soup state after the interaction or cooking tick.

        Returns:
            bool: True if no non-zero reward soup is possible from new ingredients
        """
        old_recipe = (
            Recipe(old_soup.ingredients, self.recipe_book) if old_soup.ingredients else None
        )
        new_recipe = Recipe(new_soup.ingredients, self.recipe_book)
        old_val = self.get_recipe_value(state, self.get_optimal_possible_recipe(state, old_recipe))
        new_val = self.get_recipe_value(state, self.get_optimal_possible_recipe(state, new_recipe))
        return old_val > 0 and new_val == 0

    def is_potting_useless(
        self, state: OvercookedState, old_soup: SoupState, new_soup: SoupState
    ) -> bool:
        """True if ingredient added to a soup that was already gauranteed to be worth at most 0 points

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.
            old_soup (SoupState): Soup state before the interaction or cooking tick.
            new_soup (SoupState): Soup state after the interaction or cooking tick. Accepted for
                interface compatibility; this implementation does not read it directly.

        Returns:
            bool: True if ingredient added to a soup that was already gauranteed to be worth at
                most 0 points
        """
        old_recipe = (
            Recipe(old_soup.ingredients, self.recipe_book) if old_soup.ingredients else None
        )
        old_val = self.get_recipe_value(state, self.get_optimal_possible_recipe(state, old_recipe))
        return old_val == 0

    #####################
    # TERMINAL GRAPHICS #
    #####################

    def state_string(self, state: OvercookedState) -> str:
        """String representation of the current state

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.

        Returns:
            str: String representation of the current state
        """
        players_dict = {player.position: player for player in state.players}

        grid_string = ""
        for y, terrain_row in enumerate(self.terrain_mtx):
            for x, element in enumerate(terrain_row):
                grid_string_add = ""
                if (x, y) in players_dict.keys():
                    player = players_dict[(x, y)]
                    orientation = player.orientation
                    assert orientation in Direction.ALL_DIRECTIONS

                    player_idx_lst = [
                        i for i, p in enumerate(state.players) if p.position == player.position
                    ]
                    assert len(player_idx_lst) == 1

                    grid_string_add += Action.ACTION_TO_CHAR[orientation]
                    player_object = player.held_object
                    if player_object:
                        grid_string_add += str(player_idx_lst[0])
                        if player_object.name[0] == "s":
                            # this is a soup
                            grid_string_add += str(player_object)
                        else:
                            grid_string_add += player_object.name[:1]
                    else:
                        grid_string_add += str(player_idx_lst[0])
                else:
                    grid_string_add += element
                    if element == "X" and state.has_object((x, y)):
                        state_obj = state.get_object((x, y))
                        if state_obj.name[0] == "s":
                            grid_string_add += str(state_obj)
                        else:
                            grid_string_add += state_obj.name[:1]

                    elif element == "P" and state.has_object((x, y)):
                        soup = state.get_object((x, y))
                        # display soup
                        grid_string_add += str(soup)

                grid_string += grid_string_add
                grid_string += "".join([" "] * (7 - len(grid_string_add)))
                grid_string += " "

            grid_string += "\n\n"

        if state.bonus_orders:
            grid_string += "Bonus orders: {}\n".format(state.bonus_orders)
        # grid_string += "State potential value: {}\n".format(self.potential_function(state))
        return grid_string

    ###################
    # STATE ENCODINGS #
    ###################

    @property
    def lossless_state_encoding_shape(self) -> ndarray:
        """Return the legacy spatial encoding shape and emit its deprecation warning.

        Returns:
            ndarray: the legacy spatial encoding shape and emit its deprecation warning.
        """
        warnings.warn(
            "Using the `lossless_state_encoding_shape` property is deprecated. "
            "Please use `get_lossless_state_encoding_shape` method instead",
            DeprecationWarning,
        )
        return np.array(list(self.shape) + [26])

    def get_lossless_state_encoding_shape(self) -> ndarray:
        """Return spatial layout dimensions followed by the 26 encoding channels.

        Returns:
            ndarray: spatial layout dimensions followed by the 26 encoding channels.
        """
        return np.array(list(self.shape) + [26])

    def lossless_state_encoding(
        self, overcooked_state: OvercookedState, horizon: int = 400, debug: bool = False
    ) -> Tuple[ndarray, ...]:
        """Featurizes an OvercookedState object into a stack of boolean masks that are easily readable by a CNN

        Args:
            overcooked_state (OvercookedState): Cooking state after the transition, rollout, or
                planner operation.
            horizon (int): Maximum number of environment transitions before the episode is
                truncated. Defaults to ``400``. Accepted for interface compatibility; this
                implementation does not read it directly.
            debug (bool): Whether to enable the named diagnostic, rendering, recomputation, or
                plotting behavior. Defaults to ``False``.

        Returns:
            Tuple[ndarray, ...]: One encoded observation array per player, with player-relative
                channels or engineered features.
        """
        assert self.num_players == 2, (
            "Functionality has to be added to support encondings for > 2 players"
        )
        assert type(debug) is bool
        base_map_features = [
            "pot_loc",
            "counter_loc",
            "onion_disp_loc",
            "tomato_disp_loc",
            "dish_disp_loc",
            "serve_loc",
        ]
        variable_map_features = [
            "onions_in_pot",
            "tomatoes_in_pot",
            "onions_in_soup",
            "tomatoes_in_soup",
            "soup_cook_time_remaining",
            "soup_done",
            "dishes",
            "onions",
            "tomatoes",
        ]
        urgency_features = ["urgency"]
        all_objects = overcooked_state.all_objects_list

        def make_layer(position: Tuple[int, int], value: float) -> ndarray:
            """Allocate an empty spatial feature layer for the lossless state encoding.

            Args:
                position (Tuple[int, int]): Grid coordinate in the ordering used by this
                    environment; movement and collision checks use the same ordering.
                value (float): Value copied to each player dictionary entry, or scalar fill value
                    for the encoded feature layer.

            Returns:
                ndarray: Allocate an empty spatial feature layer for the lossless state encoding.
            """
            layer = np.zeros(self.shape)
            layer[position] = value
            return layer

        def process_for_player(primary_agent_idx: int) -> ndarray:
            """Construct spatial state channels in the selected player's perspective and ordering.

            Args:
                primary_agent_idx (int): Index of the player whose action or observation is
                    selected.

            Returns:
                ndarray: Construct spatial state channels in the selected player's perspective and
                    ordering.
            """
            # Ensure that primary_agent_idx layers are ordered before other_agent_idx layers
            other_agent_idx = 1 - primary_agent_idx
            ordered_player_features = [
                "player_{}_loc".format(primary_agent_idx),
                "player_{}_loc".format(other_agent_idx),
            ] + [
                "player_{}_orientation_{}".format(i, Direction.DIRECTION_TO_INDEX[d])
                for i, d in itertools.product(
                    [primary_agent_idx, other_agent_idx],
                    Direction.ALL_DIRECTIONS,
                )
            ]

            # LAYERS = ordered_player_features + base_map_features + variable_map_features
            LAYERS = (
                ordered_player_features
                + base_map_features
                + variable_map_features
                + urgency_features
            )
            state_mask_dict = {k: np.zeros(self.shape) for k in LAYERS}

            # MAP LAYERS
            if horizon - overcooked_state.timestep < 40:
                state_mask_dict["urgency"] = np.ones(self.shape)

            for loc in self.get_counter_locations():
                state_mask_dict["counter_loc"][loc] = 1

            for loc in self.get_pot_locations():
                state_mask_dict["pot_loc"][loc] = 1

            for loc in self.get_onion_dispenser_locations():
                state_mask_dict["onion_disp_loc"][loc] = 1

            for loc in self.get_tomato_dispenser_locations():
                state_mask_dict["tomato_disp_loc"][loc] = 1

            for loc in self.get_dish_dispenser_locations():
                state_mask_dict["dish_disp_loc"][loc] = 1

            for loc in self.get_serving_locations():
                state_mask_dict["serve_loc"][loc] = 1

            # PLAYER LAYERS
            for i, player in enumerate(overcooked_state.players):
                player_orientation_idx = Direction.DIRECTION_TO_INDEX[player.orientation]
                state_mask_dict["player_{}_loc".format(i)] = make_layer(player.position, 1)
                state_mask_dict["player_{}_orientation_{}".format(i, player_orientation_idx)] = (
                    make_layer(player.position, 1)
                )

            # OBJECT & STATE LAYERS
            for obj in all_objects:
                if obj.name == "soup":
                    # removed the next line because onion doesn't have to be in all the soups?
                    # if Recipe.ONION in obj.ingredients:
                    # get the ingredients into a {object: number} dictionary
                    ingredients_dict = Counter(obj.ingredients)
                    # assert "onion" in ingredients_dict.keys()
                    if obj.position in self.get_pot_locations():
                        if obj.is_idle:
                            # 'onions_in_pot' and 'tomatoes_in_pot' are used when the soup is idling,
                            # and ingredients could still be added
                            state_mask_dict["onions_in_pot"] += make_layer(
                                obj.position, ingredients_dict["onion"]
                            )
                            state_mask_dict["tomatoes_in_pot"] += make_layer(
                                obj.position, ingredients_dict["tomato"]
                            )
                        else:
                            state_mask_dict["onions_in_soup"] += make_layer(
                                obj.position, ingredients_dict["onion"]
                            )
                            state_mask_dict["tomatoes_in_soup"] += make_layer(
                                obj.position, ingredients_dict["tomato"]
                            )
                            state_mask_dict["soup_cook_time_remaining"] += make_layer(
                                obj.position, obj.cook_time - obj._cooking_tick
                            )
                            if obj.is_ready:
                                state_mask_dict["soup_done"] += make_layer(obj.position, 1)

                    else:
                        # If player soup is not in a pot, treat it like a soup cooked with remaining time 0
                        state_mask_dict["onions_in_soup"] += make_layer(
                            obj.position, ingredients_dict["onion"]
                        )
                        state_mask_dict["tomatoes_in_soup"] += make_layer(
                            obj.position, ingredients_dict["tomato"]
                        )
                        state_mask_dict["soup_done"] += make_layer(obj.position, 1)

                elif obj.name == "dish":
                    state_mask_dict["dishes"] += make_layer(obj.position, 1)
                elif obj.name == "onion":
                    state_mask_dict["onions"] += make_layer(obj.position, 1)
                elif obj.name == "tomato":
                    state_mask_dict["tomatoes"] += make_layer(obj.position, 1)
                else:
                    raise ValueError("Unrecognized object")

            if debug:
                print("terrain----")
                print(np.array(self.terrain_mtx))
                print("-----------")
                print(len(LAYERS))
                print(len(state_mask_dict))
                for k, v in state_mask_dict.items():
                    print(k)
                    print(np.transpose(v, (1, 0)))

            # Stack of all the state masks, order decided by order of LAYERS
            state_mask_stack = np.array([state_mask_dict[layer_id] for layer_id in LAYERS])
            state_mask_stack = np.transpose(state_mask_stack, (1, 2, 0))
            assert state_mask_stack.shape[:2] == self.shape
            assert state_mask_stack.shape[2] == len(LAYERS)
            # NOTE: currently not including time left or order_list in featurization
            return np.array(state_mask_stack).astype(int)

        # NOTE: Currently not very efficient, a decent amount of computation repeated here
        num_players = len(overcooked_state.players)
        final_obs_for_players = tuple(process_for_player(i) for i in range(num_players))
        return final_obs_for_players

    @property
    def featurize_state_shape(self) -> Tuple[int]:
        """Return the legacy two-pot feature-vector shape and emit its deprecation warning.

        Returns:
            Tuple[int]: the legacy two-pot feature-vector shape and emit its deprecation
                warning.
        """
        warnings.warn(
            "Using the `featurize_state_shape` property is deprecated. "
            "Please use `get_featurize_state_shape` method instead",
            DeprecationWarning,
        )
        return self.get_featurize_state_shape(2)

    def get_featurize_state_shape(self, num_pots: int = 2) -> Tuple[int]:
        """Compute the flattened feature-vector width for the configured player and pot counts.

        Args:
            num_pots (int): Number of pot feature slots represented in the engineered cooking
                observation. Defaults to ``2``.

        Returns:
            Tuple[int]: Tuple containing ``total_features`` in that order.
        """
        num_pot_features = 10
        base_features = 28
        total_features = self.num_players * (num_pots * num_pot_features + base_features)
        return (total_features,)

    @staticmethod
    def _feature_planner(
        source: Union[MediumLevelActionManager, MotionPlanner],
    ) -> MotionPlanner:
        """Resolve the distance table used by both observation interfaces.

        Args:
            source: A planning agent's action manager or the simulator's
                single-player motion planner.

        Returns:
            The planner that measures distances from one player's pose.
        """
        # The planner module imports this grid class when defining the graph.
        from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.planning.planners import (
            MotionPlanner,
        )

        return source if isinstance(source, MotionPlanner) else source.motion_planner

    def featurize_state(
        self,
        overcooked_state: OvercookedState,
        mlam: Union[MediumLevelActionManager, MotionPlanner],
        num_pots: int = 2,
        **kwargs: Any,
    ) -> Tuple[ndarray, ...]:
        """Encode state with some manually designed features. Works for arbitrary number of players

        Args:
            overcooked_state (OvercookedState): state we wish to featurize
            mlam: Single-player planner or an action manager providing one.
            num_pots (int): Encode the state (ingredients, whether cooking or not, etc) of the
                'num_pots' closest pots to each player. If i < num_pots pots are reachable by
                player i, then pots [i+1, num_pots] are encoded as all zeros. Changing this
                impacts the shape of the feature encoding Defaults to ``2``.
            kwargs (Any): Additional named options forwarded to the wrapped implementation or
                configuration builder. Accepted for interface compatibility; this implementation
                does not read it directly.

        Returns:
            Tuple[ndarray, ...]: One encoded observation array per player, with player-relative
                channels or engineered features.
        """

        planner = self._feature_planner(mlam)
        all_features = {}

        def concat_dicts(a: Dict[str, ndarray], b: Dict[str, ndarray]) -> Dict[str, Any]:
            """Combine ordered feature dictionaries into the vector representation assembled for a
            player.

            Args:
                a (Dict[str, ndarray]): Ordered feature mapping to concatenate with the other player
                    feature mapping.
                b (Dict[str, ndarray]): Ordered feature mapping to concatenate with the other player
                    feature mapping.

            Returns:
                Dict[str, Any]: Combine ordered feature dictionaries into the vector representation
                    assembled for a player.
            """
            return {**a, **b}

        def make_closest_feature(
            idx: int, player: PlayerState, name: str, locations: Sequence[Tuple[int, int]]
        ) -> Dict[str, Any]:
            """Compute (x, y) deltas to the closest feature of type `name`, and save it in the features dict

            Args:
                idx (int): Zero-based entry or graph-node index in the corresponding collection.
                player (PlayerState): Selected player state, including position, orientation, and
                    any held object.
                name (str): Identifier selecting the environment, algorithm, component, or named
                    resource used by this operation.
                locations (Sequence[Tuple[int, int]]): Grid locations included in the candidate
                    interaction or counter set.

            Returns:
                Dict[str, Any]: Compute (x, y) deltas to the closest feature of type `name`, and
                    save it in the features dict
            """
            feat_dict = {}
            obj = None
            held_obj = player.held_object
            held_obj_name = held_obj.name if held_obj else "none"
            if held_obj_name == name:
                obj = held_obj
                feat_dict["p{}_closest_{}".format(i, name)] = (0, 0)
            else:
                loc, deltas = self.get_deltas_to_closest_location(player, locations, mlam)
                if loc and overcooked_state.has_object(loc):
                    obj = overcooked_state.get_object(loc)
                feat_dict["p{}_closest_{}".format(idx, name)] = deltas

            if name == "soup":
                num_onions = num_tomatoes = 0
                if obj:
                    ingredients_cnt = Counter(obj.ingredients)
                    num_onions, num_tomatoes = (
                        ingredients_cnt["onion"],
                        ingredients_cnt["tomato"],
                    )
                feat_dict["p{}_closest_soup_n_onions".format(i)] = [num_onions]
                feat_dict["p{}_closest_soup_n_tomatoes".format(i)] = [num_tomatoes]

            return feat_dict

        def make_pot_feature(
            idx: int,
            player: PlayerState,
            pot_idx: int,
            pot_loc: Tuple[int, int],
            pot_states: Dict[str, Any],
        ) -> Dict[str, Any]:
            """Encode pot at pot_loc relative to 'player'

            Args:
                idx (int): Zero-based entry or graph-node index in the corresponding collection.
                player (PlayerState): Selected player state, including position, orientation, and
                    any held object.
                pot_idx (int): Index of the pot feature being added to the player observation.
                pot_loc (Tuple[int, int]): Grid position used by movement, distance, or
                    feature-location calculations.
                pot_states (Dict[str, Any]): Feature-location or object-state lookup used to select
                    feasible cooking and interaction goals.

            Returns:
                Dict[str, Any]: Encode pot at pot_loc relative to 'player'
            """
            # Pot doesn't exist
            feat_dict = {}
            if not pot_loc:
                feat_dict["p{}_closest_pot_{}_exists".format(idx, pot_idx)] = [0]
                feat_dict["p{}_closest_pot_{}_is_empty".format(idx, pot_idx)] = [0]
                feat_dict["p{}_closest_pot_{}_is_full".format(idx, pot_idx)] = [0]
                feat_dict["p{}_closest_pot_{}_is_cooking".format(idx, pot_idx)] = [0]
                feat_dict["p{}_closest_pot_{}_is_ready".format(idx, pot_idx)] = [0]
                feat_dict["p{}_closest_pot_{}_num_onions".format(idx, pot_idx)] = [0]
                feat_dict["p{}_closest_pot_{}_num_tomatoes".format(idx, pot_idx)] = [0]
                feat_dict["p{}_closest_pot_{}_cook_time".format(idx, pot_idx)] = [0]
                feat_dict["p{}_closest_pot_{}".format(idx, pot_idx)] = (0, 0)
                return feat_dict

            # Get position information
            deltas = self.get_deltas_to_location(player, pot_loc)

            # Get pot state info
            is_empty = int(pot_loc in self.get_empty_pots(pot_states))
            is_full = int(pot_loc in self.get_full_pots(pot_states))
            is_cooking = int(pot_loc in self.get_cooking_pots(pot_states))
            is_ready = int(pot_loc in self.get_ready_pots(pot_states))

            # Get soup state info
            num_onions = num_tomatoes = 0
            cook_time_remaining = 0
            if not is_empty:
                soup = overcooked_state.get_object(pot_loc)
                ingredients_cnt = Counter(soup.ingredients)
                num_onions, num_tomatoes = (
                    ingredients_cnt["onion"],
                    ingredients_cnt["tomato"],
                )
                cook_time_remaining = 0 if soup.is_idle else soup.cook_time_remaining

            # Encode pot and soup info
            feat_dict["p{}_closest_pot_{}_exists".format(idx, pot_idx)] = [1]
            feat_dict["p{}_closest_pot_{}_is_empty".format(idx, pot_idx)] = [is_empty]
            feat_dict["p{}_closest_pot_{}_is_full".format(idx, pot_idx)] = [is_full]
            feat_dict["p{}_closest_pot_{}_is_cooking".format(idx, pot_idx)] = [is_cooking]
            feat_dict["p{}_closest_pot_{}_is_ready".format(idx, pot_idx)] = [is_ready]
            feat_dict["p{}_closest_pot_{}_num_onions".format(idx, pot_idx)] = [num_onions]
            feat_dict["p{}_closest_pot_{}_num_tomatoes".format(idx, pot_idx)] = [num_tomatoes]
            feat_dict["p{}_closest_pot_{}_cook_time".format(idx, pot_idx)] = [cook_time_remaining]
            feat_dict["p{}_closest_pot_{}".format(idx, pot_idx)] = deltas

            return feat_dict

        IDX_TO_OBJ = ["onion", "soup", "dish", "tomato"]
        OBJ_TO_IDX = {o_name: idx for idx, o_name in enumerate(IDX_TO_OBJ)}

        counter_objects = self.get_counter_objects_dict(overcooked_state)
        pot_states = self.get_pot_states(overcooked_state)

        for i, player in enumerate(overcooked_state.players):
            # Player info
            orientation_idx = Direction.DIRECTION_TO_INDEX[player.orientation]
            all_features["p{}_orientation".format(i)] = np.eye(4)[orientation_idx]
            obj = player.held_object

            if obj is None:
                held_obj_name = "none"
                all_features["p{}_objs".format(i)] = np.zeros(len(IDX_TO_OBJ))
            else:
                held_obj_name = obj.name
                obj_idx = OBJ_TO_IDX[held_obj_name]
                all_features["p{}_objs".format(i)] = np.eye(len(IDX_TO_OBJ))[obj_idx]

            # Closest feature for each object type
            all_features = concat_dicts(
                all_features,
                make_closest_feature(
                    i,
                    player,
                    "onion",
                    self.get_onion_dispenser_locations() + counter_objects["onion"],
                ),
            )
            all_features = concat_dicts(
                all_features,
                make_closest_feature(
                    i,
                    player,
                    "tomato",
                    self.get_tomato_dispenser_locations() + counter_objects["tomato"],
                ),
            )
            all_features = concat_dicts(
                all_features,
                make_closest_feature(
                    i,
                    player,
                    "dish",
                    self.get_dish_dispenser_locations() + counter_objects["dish"],
                ),
            )
            all_features = concat_dicts(
                all_features,
                make_closest_feature(i, player, "soup", counter_objects["soup"]),
            )
            all_features = concat_dicts(
                all_features,
                make_closest_feature(i, player, "serving", self.get_serving_locations()),
            )
            all_features = concat_dicts(
                all_features,
                make_closest_feature(
                    i,
                    player,
                    "empty_counter",
                    self.get_empty_counter_locations(overcooked_state),
                ),
            )

            # Closest pots info
            pot_locations = self.get_pot_locations().copy()
            for pot_idx in range(num_pots):
                _, closest_pot_loc = planner.min_cost_to_feature(
                    player.pos_and_or, pot_locations, with_argmin=True
                )
                pot_features = make_pot_feature(i, player, pot_idx, closest_pot_loc, pot_states)
                all_features = concat_dicts(all_features, pot_features)

                if closest_pot_loc:
                    pot_locations.remove(closest_pot_loc)

            # Adjacent features info
            for direction, pos_and_feat in enumerate(self.get_adjacent_features(player)):
                _, feat = pos_and_feat
                all_features["p{}_wall_{}".format(i, direction)] = [0] if feat == " " else [1]

        # Convert all list and tuple values to np.arrays
        features_np = {k: np.array(v) for k, v in all_features.items()}

        player_features = []  # Non-position player-specific features
        player_absolute_positions = []  # Position player-specific features
        player_relative_positions = []  # Relative position player-specific features

        # Compute all player-centric features for each player
        for i, player_i in enumerate(overcooked_state.players):
            # All absolute player-centric features
            player_i_dict = {k: v for k, v in features_np.items() if k[:2] == "p{}".format(i)}
            features = np.concatenate(list(player_i_dict.values()))
            abs_pos = np.array(player_i.position)

            # Calculate position relative to all other players
            rel_pos = []
            for player_j in overcooked_state.players:
                if player_i == player_j:
                    continue
                pj_rel_to_pi = np.array(pos_distance(player_j.position, player_i.position))
                rel_pos.append(pj_rel_to_pi)
            rel_pos = np.concatenate(rel_pos)

            player_features.append(features)
            player_absolute_positions.append(abs_pos)
            player_relative_positions.append(rel_pos)

        # Compute a symmetric, player-centric encoding of features for each player
        ordered_features = []
        for i, player_i in enumerate(overcooked_state.players):
            player_i_features = player_features[i]
            player_i_abs_pos = player_absolute_positions[i]
            player_i_rel_pos = player_relative_positions[i]
            other_player_features = np.concatenate(
                [feats for j, feats in enumerate(player_features) if j != i]
            )
            player_i_ordered_features = np.squeeze(
                np.concatenate(
                    [
                        player_i_features,
                        other_player_features,
                        player_i_rel_pos,
                        player_i_abs_pos,
                    ]
                )
            )
            ordered_features.append(player_i_ordered_features)

        return ordered_features

    def get_deltas_to_closest_location(
        self,
        player: PlayerState,
        locations: Sequence[Tuple[int, int]],
        mlam: Union[MediumLevelActionManager, MotionPlanner],
    ) -> Tuple[Any, Union[Tuple[int, int], Tuple[Any, Any]]]:
        """Find the cheapest reachable feature using the motion planner and return its location and
        coordinate deltas.

        Args:
            player (PlayerState): Selected player state, including position, orientation, and
                any held object.
            locations (Sequence[Tuple[int, int]]): Grid locations included in the candidate
                interaction or counter set.
            mlam: Single-player planner or an action manager providing one.

        Returns:
            Tuple[Any, Union[Tuple[int, int], Tuple[Any, Any]]]: Tuple containing
                ``closest_loc``, ``deltas`` in that order.
        """
        _, closest_loc = self._feature_planner(mlam).min_cost_to_feature(
            player.pos_and_or,
            locations,
            with_argmin=True,
        )
        deltas = self.get_deltas_to_location(player, closest_loc)
        return closest_loc, deltas

    @staticmethod
    def get_deltas_to_location(
        player: PlayerState, location: Tuple[int, int]
    ) -> Union[Tuple[int, int], Tuple[Any, Any]]:
        """Return relative coordinate deltas, using zeros when no location is available.

        Args:
            player (PlayerState): Selected player state, including position, orientation, and
                any held object.
            location (Tuple[int, int]): Grid coordinate in the ordering used by this
                environment; movement and collision checks use the same ordering.

        Returns:
            Union[Tuple[int, int], Tuple[Any, Any]]: relative coordinate deltas, using zeros
                when no location is available.
        """
        if location is None:
            # any object that does not exist, or I am carrying is going to show up as a (0, 0),
            # but I can disambiguate the two possibilities by looking at the features
            # for what kind of object I'm carrying
            return 0, 0
        dy_loc, dx_loc = pos_distance(location, player.position)
        return dy_loc, dx_loc

    ###############################
    # POTENTIAL REWARD SHAPING FN #
    ###############################

    def potential_function(
        self, state: OvercookedState, mp: MotionPlanner, gamma: float = 0.99
    ) -> float:
        """Essentially, this is the ɸ(s) function.

        The main goal here to approximately infer the actions of an optimal agent, and derive an estimate for the value
        function of the optimal policy. The perfect potential function is indeed the value function

        At a high level, we assume each agent acts independetly, and greedily optimally, and then, using the decay factor "gamma",
        we calculate the expected discounted reward under this policy

        Some implementation details:
            * the process of delivering a soup is broken into 4 steps
                * Step 1: placing the first ingredient into an empty pot
                * Step 2: placing the remaining ingredients in the pot
                * Step 3: cooking the soup/retreiving a dish with which to serve the soup
                * Step 4: delivering the soup once it is in a dish
            * Here is an exhaustive list of the greedy assumptions made at each step
                * step 1:
                    * If an agent is holding an ingredient that could be used to cook an optimal soup, it will use it in that soup
                    * If no such optimal soup exists, but there is an empty pot, the agent will place the ingredient there
                    * If neither of the above cases holds, no potential is awarded for possessing the ingredient
                * step 2:
                    * The agent will always try to cook the highest valued soup possible based on the current ingredients in a pot
                    * Any agent possessing a missing ingredient for an optimal soup will travel directly to the closest such pot
                    * If the optimal soup has all ingredients, the closest agent not holding anything will go to cook it
                * step 3:
                    * Any player holding a dish attempts to serve the highest valued soup based on recipe values and cook time remaining
                * step 4:
                    * Any agent holding a soup will go directly to the nearest serving area
            * At every step, the expected reward is discounted by multiplying the optimal reward by gamma ^ (estimated #steps to complete greedy action)
            * In the case that certain actions are infeasible (i.e. an agent is holding a soup in step 4, but no path exists to a serving
              area), estimated number of steps in order to complete the action defaults to `max_steps`
            * Cooperative behavior between the two agents is not considered for complexity reasons
            * Soups that are worth <1 points are rounded to be worth 1 point. This is to incentivize the agent to cook a worthless soup
              that happens to be in a pot in order to free up the pot

        Args:
            state (OvercookedState): Complete cooking state, including players, objects, orders,
                and the current timestep.
            mp (MotionPlanner): Planner caching paths and costs between oriented grid positions.
            gamma (float): Discount factor multiplying rewards or bootstrap values one
                transition into the future. Defaults to ``0.99``.

        Returns:
            float: Recipe delivery value or potential score after the configured bonuses and
                discounts.
        """
        # Constants needed for potential function
        potential_params = {
            "gamma": gamma,
            "tomato_value": self.recipe_book._tomato_value or 13,
            "onion_value": self.recipe_book._onion_value or 21,
            **POTENTIAL_CONSTANTS.get(self.layout_name, POTENTIAL_CONSTANTS["default"]),
        }
        pot_states = self.get_pot_states(state)

        # Base potential value is the geometric sum of making optimal soups infinitely
        (
            opt_recipe,
            discounted_opt_recipe_value,
        ) = self.get_optimal_possible_recipe(
            state,
            None,
            discounted=True,
            potential_params=potential_params,
            return_value=True,
        )
        opt_recipe_value = self.get_recipe_value(state, opt_recipe)
        discount = discounted_opt_recipe_value / opt_recipe_value
        steady_state_value = (discount / (1 - discount)) * opt_recipe_value
        potential = steady_state_value

        # Get list of all soups that have >0 ingredients, sorted based on value of best possible recipe
        idle_soups = [
            state.get_object(pos) for pos in self.get_full_but_not_cooking_pots(pot_states)
        ]
        idle_soups.extend(
            [state.get_object(pos) for pos in self.get_partially_full_pots(pot_states)]
        )
        idle_soups = sorted(
            idle_soups,
            key=lambda soup: self.get_optimal_possible_recipe(
                state,
                Recipe(soup.ingredients, self.recipe_book),
                discounted=True,
                potential_params=potential_params,
                return_value=True,
            )[1],
            reverse=True,
        )

        # Build mapping of non_idle soups to the potential value each one will contribue
        # Default potential value is maximimal discount for last two steps applied to optimal recipe value
        cooking_soups = [state.get_object(pos) for pos in self.get_cooking_pots(pot_states)]
        done_soups = [state.get_object(pos) for pos in self.get_ready_pots(pot_states)]
        non_idle_soup_vals = {
            soup: gamma
            ** (
                potential_params["max_delivery_steps"]
                + max(
                    potential_params["max_pickup_steps"],
                    soup.cook_time - soup._cooking_tick,
                )
            )
            * max(self.get_recipe_value(state, soup.recipe), 1)
            for soup in cooking_soups + done_soups
        }

        # Get a descriptive list of players based on different attributes
        # Note that these lists are mutually exclusive
        players_holding_soups = [
            player
            for player in state.players
            if player.has_object() and player.get_object().name == "soup"
        ]
        players_holding_dishes = [
            player
            for player in state.players
            if player.has_object() and player.get_object().name == "dish"
        ]
        players_holding_tomatoes = [
            player
            for player in state.players
            if player.has_object() and player.get_object().name == Recipe.TOMATO
        ]
        players_holding_onions = [
            player
            for player in state.players
            if player.has_object() and player.get_object().name == Recipe.ONION
        ]
        players_holding_nothing = [player for player in state.players if not player.has_object()]

        ### Step 4 potential ###

        # Add potential for each player with a soup
        for player in players_holding_soups:
            # Even if delivery_dist is infinite, we still award potential
            # (as an agent might need to pass the soup to other player first)
            delivery_dist = mp.min_cost_to_feature(player.pos_and_or, self.terrain_pos_dict["S"])
            potential += gamma ** min(delivery_dist, potential_params["max_delivery_steps"]) * max(
                self.get_recipe_value(state, player.get_object().recipe), 1
            )

        ### Step 3 potential ###

        # Reweight each non-idle soup value based on agents with
        # dishes performing greedily-optimally as outlined in docstring
        for player in players_holding_dishes:
            best_pickup_soup = None
            best_pickup_value = 0

            # Find the best soup to pick up with dish agent currently has
            for soup in non_idle_soup_vals:
                # How far away the soup is (inf if not-reachable)
                pickup_dist = mp.min_cost_to_feature(player.pos_and_or, [soup.position])

                # mask to award zero score if not reachable
                # Note: this means that potentially "useful" dish pickups
                # (where agent passes the dish to the other agent that can reach the soup)
                # do not recive a potential bump
                is_useful = int(pickup_dist < np.inf)

                # Always assume worst-case discounting for step 4,
                # and bump zero-valued soups to 1 as mentioned in docstring
                pickup_soup_value = gamma ** potential_params["max_delivery_steps"] * max(
                    self.get_recipe_value(state, soup.recipe), 1
                )
                cook_time_remaining = soup.cook_time - soup._cooking_tick
                discount = gamma ** max(
                    cook_time_remaining,
                    min(pickup_dist, potential_params["max_pickup_steps"]),
                )

                # Final discount-adjusted value for this player pursuing this soup
                pickup_value = discount * pickup_soup_value * is_useful

                # Update the best soup found for this player
                if pickup_dist < np.inf and pickup_value > best_pickup_value:
                    best_pickup_soup = soup
                    best_pickup_value = pickup_value

            # Set best-case score for this soup. Can only improve upon previous players policies
            # Note cooperative policies between players not considered
            if best_pickup_soup:
                non_idle_soup_vals[best_pickup_soup] = max(
                    non_idle_soup_vals[best_pickup_soup], best_pickup_value
                )

        # Apply potential for each idle soup as calculated above
        for soup in non_idle_soup_vals:
            potential += non_idle_soup_vals[soup]

        ### Step 2 potential ###

        # Iterate over idle soups in decreasing order of value so we greedily prioritize higher valued soups
        for soup in idle_soups:
            # Calculate optimal recipe
            curr_recipe = Recipe(soup.ingredients, self.recipe_book)
            opt_recipe = self.get_optimal_possible_recipe(
                state,
                curr_recipe,
                discounted=True,
                potential_params=potential_params,
            )

            # Calculate missing ingredients needed to complete the optimal recipe
            missing_ingredients = list(opt_recipe.ingredients)
            for ingredient in soup.ingredients:
                missing_ingredients.remove(ingredient)

            # Base discount for steps 3-4
            discount = gamma ** (
                max(potential_params["max_pickup_steps"], opt_recipe.time)
                + potential_params["max_delivery_steps"]
            )

            # Add a multiplicative discount for each needed ingredient
            # (this has the effect of giving more award to soups that are closer to being completed)
            for ingredient in missing_ingredients:
                # Players who might have an ingredient we need
                pertinent_players = (
                    players_holding_tomatoes
                    if ingredient == Recipe.TOMATO
                    else players_holding_onions
                )
                dist = np.inf
                closest_player = None

                # Find the closest player with ingredient we need
                for player in pertinent_players:
                    curr_dist = mp.min_cost_to_feature(player.pos_and_or, [soup.position])
                    if curr_dist < dist:
                        dist = curr_dist
                        closest_player = player

                # Update discount to account for adding this missing ingredient
                # (defaults to min_coeff if no pertinent players exist)
                discount *= gamma ** min(dist, potential_params["pot_{}_steps".format(ingredient)])

                # Cross off this player's ingredient contribution, so it can't be double-counted
                if closest_player:
                    pertinent_players.remove(closest_player)

            # Update discount to account for the time it takes to start the soup cooking
            # once the last ingredient is added
            if missing_ingredients:
                # We assume it only takes one timestep if there are missing ingredients
                # since the agent delivering the last ingredient will be at the pot already
                discount *= gamma
            else:
                # Otherwise, we assume that every player holding nothing will make a beeline
                # to this soup since it's already optimal
                cook_dist = min(
                    [
                        mp.min_cost_to_feature(player.pos_and_or, [soup.position])
                        for player in players_holding_nothing
                    ],
                    default=np.inf,
                )
                discount *= gamma ** min(cook_dist, potential_params["max_pickup_steps"])

            potential += discount * max(self.get_recipe_value(state, opt_recipe), 1)

        ### Step 1 Potential ###

        # Add potential for each tomato that is left over after using all others to complete optimal recipes
        for player in players_holding_tomatoes:
            # will be inf if there exists no empty pot that is reachable
            dist = mp.min_cost_to_feature(player.pos_and_or, self.get_empty_pots(pot_states))
            is_useful = int(dist < np.inf)
            discount = (
                gamma
                ** (
                    min(potential_params["pot_tomato_steps"], dist)
                    + potential_params["max_pickup_steps"]
                    + potential_params["max_delivery_steps"]
                )
                * is_useful
            )
            potential += discount * potential_params["tomato_value"]

        # Add potential for each onion that is remaining after using others to complete optimal recipes if possible
        for player in players_holding_onions:
            dist = mp.min_cost_to_feature(player.pos_and_or, self.get_empty_pots(pot_states))
            is_useful = int(dist < np.inf)
            discount = (
                gamma
                ** (
                    min(potential_params["pot_onion_steps"], dist)
                    + potential_params["max_pickup_steps"]
                    + potential_params["max_delivery_steps"]
                )
                * is_useful
            )
            potential += discount * potential_params["onion_value"]

        # At last
        return potential
