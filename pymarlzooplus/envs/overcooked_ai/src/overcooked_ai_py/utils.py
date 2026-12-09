from __future__ import annotations

import cProfile
import io
import json
import os
import pickle
import pstats
import tempfile
import uuid
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    Type,
    Union,
)

import numpy as np

from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.static import LAYOUTS_DIR

if TYPE_CHECKING:
    from numpy import ndarray

    from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.mdp.overcooked_mdp import (
        ObjectState,
    )


# I/O


def save_pickle(data: Any, filename: str) -> None:
    """Serialize data with the highest pickle protocol, appending .pickle when absent.

    Args:
        data (Any): Serialized payload, image data, or trajectory mapping accepted by this
            utility; the caller determines its concrete schema.
        filename (str): Filesystem path used to load or save the requested configuration,
            model, image, or result data.

    Returns:
        None: Updates checkpoint files or the existing instance's restored state.
    """
    with open(fix_filetype(filename, ".pickle"), "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(filename: str) -> Any:
    """Deserialize a trusted pickle file, appending .pickle when absent.

    Args:
        filename (str): Filesystem path used to load or save the requested configuration,
            model, image, or result data.

    Returns:
        Any: Deserialized payload or wrapped callback/property result; the caller determines
            its concrete type.
    """
    with open(fix_filetype(filename, ".pickle"), "rb") as f:
        return pickle.load(f)


def load_dict_from_file(filepath: str) -> Dict[str, Any]:
    """Evaluate the Python expression stored in a trusted dictionary or layout file.

    Args:
        filepath (str): Directory or file path used to load or save the requested data.

    Returns:
        Dict[str, Any]: Deserialized dictionary containing the saved data or layout
            parameters.
    """
    with open(filepath, "r") as f:
        return eval(f.read())


def save_dict_to_file(dic: Dict[str, Any], filename: str) -> None:
    """Write a shallow dictionary conversion as a Python literal in a .txt file.

    Args:
        dic (Dict[str, Any]): Dictionary serialized to or reconstructed from the requested
            file.
        filename (str): Filesystem path used to load or save the requested configuration,
            model, image, or result data.

    Returns:
        None: Updates checkpoint files or the existing instance's restored state.
    """
    dic = dict(dic)
    with open(fix_filetype(filename, ".txt"), "w") as f:
        f.write(str(dic))


def load_dict_from_txt(filename: str) -> Dict[str, Any]:
    """Read a trusted dictionary literal, appending .txt when absent.

    Args:
        filename (str): Filesystem path used to load or save the requested configuration,
            model, image, or result data.

    Returns:
        Dict[str, Any]: Deserialized dictionary containing the saved data or layout
            parameters.
    """
    return load_dict_from_file(fix_filetype(filename, ".txt"))


def save_as_json(data: Any, filename: str) -> str:
    """Serialize data to a .json file and return the original filename argument.

    Args:
        data (Any): Serialized payload, image data, or trajectory mapping accepted by this
            utility; the caller determines its concrete schema.
        filename (str): Filesystem path used to load or save the requested configuration,
            model, image, or result data.

    Returns:
        str: Filesystem location read from or written to by this operation; parent
            directories must satisfy the method's creation requirements.
    """
    with open(fix_filetype(filename, ".json"), "w") as outfile:
        json.dump(data, outfile)
    return filename


def load_from_json(filename: str) -> Any:
    """Decode JSON data from a filename with an optional .json suffix.

    Args:
        filename (str): Filesystem path used to load or save the requested configuration,
            model, image, or result data.

    Returns:
        Any: Deserialized payload or wrapped callback/property result; the caller determines
            its concrete type.
    """
    with open(fix_filetype(filename, ".json"), "r") as json_file:
        return json.load(json_file)


def iterate_over_json_files_in_dir(dir_path: str) -> List[str]:
    """Return a list of .json paths directly inside the directory, without recursion.

    Args:
        dir_path (str): Directory or file path used to load or save the requested data.

    Returns:
        List[str]: a list of .json paths directly inside the directory, without recursion.
    """
    pathlist = Path(dir_path).glob("*.json")
    return [str(path) for path in pathlist]


def fix_filetype(path: str, filetype: str) -> str:
    """Append the requested suffix unless the path already ends with it.

    Args:
        path (str): Filesystem path used to load or save the requested configuration, model,
            image, or result data.
        filetype (str): Filename suffix or extension used for generated output files.

    Returns:
        str: Append the requested suffix unless the path already ends with it.
    """
    if path[-len(filetype) :] == filetype:
        return path
    else:
        return path + filetype


def generate_temporary_file_path(
    file_name: Optional[str] = None, prefix: str = "", suffix: str = "", extension: str = ""
) -> str:
    """Build a path in the temporary directory without creating the file.

    A UUID supplies the filename when omitted; prefix, suffix, and extension are then applied.

    Args:
        file_name (Optional[str]): Directory or file path used to load or save the requested
            data. Defaults to ``None``.
        prefix (str): Prefix attached to generated paths, labels, or logged statistic names.
            Defaults to ``''``.
        suffix (str): Filename suffix or extension used for generated output files. Defaults
            to ``''``.
        extension (str): Filename suffix or extension used for generated output files.
            Defaults to ``''``.

    Returns:
        str: Build a path in the temporary directory without creating the file.
    """
    if file_name is None:
        file_name = str(uuid.uuid1())
    if extension and not extension.startswith("."):
        extension = "." + extension
    file_name = prefix + file_name + suffix + extension
    return os.path.join(tempfile.gettempdir(), file_name)


# MDP


def cumulative_rewards_from_rew_list(rews: Sequence[float]) -> List[float]:
    """Return the reward accumulated strictly before each timestep.

    The first entry is zero; entry t sums rews[:t] so HUD scores align with pre-action states.

    Args:
        rews (Sequence[float]): Rewards in chronological order, accumulated into prefix
            returns.

    Returns:
        List[float]: the reward accumulated strictly before each timestep.
    """
    # A recorded state precedes its transition reward, so the cumulative score excludes reward t.
    return [sum(rews[:t]) for t in range(len(rews))]


# Gridworld


def manhattan_distance(pos1: Tuple[int, int], pos2: Tuple[int, int]) -> int:
    """Returns manhattan distance between two points in (x, y) format

    Args:
        pos1 (Tuple[int, int]): Grid coordinate in the ordering used by this environment;
            movement and collision checks use the same ordering.
        pos2 (Tuple[int, int]): Grid coordinate in the ordering used by this environment;
            movement and collision checks use the same ordering.

    Returns:
        int: Returns manhattan distance between two points in (x, y) format
    """
    return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])


def pos_distance(pos0: Tuple[int, int], pos1: Tuple[int, int]) -> Tuple[ndarray, ...]:
    """Return the signed coordinate displacement pos0 - pos1 as a tuple.

    Args:
        pos0 (Tuple[int, int]): Grid position used by movement, distance, or
            feature-location calculations.
        pos1 (Tuple[int, int]): Grid coordinate in the ordering used by this environment;
            movement and collision checks use the same ordering.

    Returns:
        Tuple[ndarray, ...]: the signed coordinate displacement pos0 - pos1 as a tuple.
    """
    return tuple(np.array(pos0) - np.array(pos1))


# Randomness


def rnd_uniform(low: Union[float, ndarray], high: Union[float, ndarray]) -> Union[float, ndarray]:
    """Draw a continuous uniform sample, returning the bound itself for a degenerate interval.

    Args:
        low (Union[float, ndarray]): Lower or upper sampling bound, broadcast to the
            requested random-array shape.
        high (Union[float, ndarray]): Lower or upper sampling bound, broadcast to the
            requested random-array shape.

    Returns:
        Union[float, ndarray]: Draw a continuous uniform sample, returning the bound itself
            for a degenerate interval.
    """
    if low == high:
        return low
    return np.random.uniform(low, high)


def rnd_int_uniform(
    low: Union[float, ndarray], high: Union[float, ndarray]
) -> Union[float, ndarray]:
    """Draw an integer uniformly from the inclusive interval [low, high].

    Args:
        low (Union[float, ndarray]): Lower or upper sampling bound, broadcast to the
            requested random-array shape.
        high (Union[float, ndarray]): Lower or upper sampling bound, broadcast to the
            requested random-array shape.

    Returns:
        Union[float, ndarray]: Draw an integer uniformly from the inclusive interval [low,
            high].
    """
    if low == high:
        return low
    return np.random.choice(range(low, high + 1))


# Statistics


def std_err(lst: Sequence[float]) -> ndarray:
    """Computes the standard error

    Args:
        lst (Sequence[float]): Numeric observations used to estimate the sample mean or
            standard error.

    Returns:
        ndarray: Computes the standard error
    """
    sd = np.std(lst)
    n = len(lst)
    return sd / np.sqrt(n)


def mean_and_std_err(lst: Sequence[float]) -> Tuple[Union[float, ndarray], ndarray]:
    """Mean and standard error of the list

    Args:
        lst (Sequence[float]): Numeric observations used to estimate the sample mean or
            standard error.

    Returns:
        Tuple[Union[float, ndarray], ndarray]: Tuple containing ``mu``, ``std_err(lst)`` in
            that order.
    """
    mu = np.mean(lst)
    return mu, std_err(lst)


# Other utils


def dict_mean_and_std_err(d: Dict[str, Sequence[Any]]) -> Dict[str, Any]:
    """Map each dictionary key to the mean and standard error of its iterable value.

    Args:
        d (Dict[str, Sequence[Any]]): Dictionary of aligned value sequences to summarize or
            select by index.

    Returns:
        Dict[str, Any]: Map each dictionary key to the mean and standard error of its
            iterable value.
    """
    assert all(isinstance(v, Iterable) for v in d.values())
    result = {}
    for k, v in d.items():
        result[k] = mean_and_std_err(v)
    return result


def append_dictionaries(dictionaries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Append many dictionaries with numbers as values into one dictionary with lists as values.

    {a: 1, b: 2}, {a: 3, b: 0}  ->  {a: [1, 3], b: [2, 0]}

    Args:
        dictionaries (Sequence[Dict[str, Any]]): Dictionaries whose corresponding fields are
            combined in input order.

    Returns:
        Dict[str, Any]: Append many dictionaries with numbers as values into one dictionary
            with lists as values.
    """
    assert all(set(d.keys()) == set(dictionaries[0].keys()) for d in dictionaries), (
        "All key sets are the same across all dicts"
    )
    final_dict = defaultdict(list)
    for d in dictionaries:
        for k, v in d.items():
            final_dict[k].append(v)
    return dict(final_dict)


def merge_dictionaries(dictionaries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge many dictionaries by extending them to one another.
    {a: [1, 7], b: [2, 5]}, {a: [3], b: [0]}  ->  {a: [1, 7, 3], b: [2, 5, 0]}

    Args:
        dictionaries (Sequence[Dict[str, Any]]): Dictionaries whose corresponding fields are
            combined in input order.

    Returns:
        Dict[str, Any]: Merge many dictionaries by extending them to one another. {a: [1,
            7], b: [2, 5]}, {a: [3], b: [0]}  ->  {a: [1, 7, 3], b: [2, 5, 0]}
    """
    assert all(set(d.keys()) == set(dictionaries[0].keys()) for d in dictionaries), (
        "All key sets are the same across all dicts"
    )
    final_dict = defaultdict(list)
    for d in dictionaries:
        for k, v in d.items():
            final_dict[k].extend(v)
    return dict(final_dict)


def rm_idx_from_dict(d: Dict[str, Sequence[Any]], idx: int) -> Dict[str, Any]:
    """Takes in a dictionary with lists as values, and returns
    a dictionary with lists as values, but containing
    only the desired index

    NOTE: this is a MUTATING METHOD, returns the POPPED IDX

    Args:
        d (Dict[str, Sequence[Any]]): Dictionary of aligned value sequences to summarize or
            select by index.
        idx (int): Zero-based entry or graph-node index in the corresponding collection.

    Returns:
        Dict[str, Any]: Takes in a dictionary with lists as values, and returns a dictionary
            with lists as values, but containing only the desired index
    """
    assert all(isinstance(v, Iterable) for v in d.values())
    new_d = {}
    for k, v in d.items():
        new_d[k] = [d[k].pop(idx)]
    return new_d


def take_indexes_from_dict(
    d: Dict[str, Sequence[Any]], indices: Sequence[int], keys_to_ignore: Sequence[str] = ()
) -> Dict[str, Any]:
    """Takes in a dictionary with lists as values, and returns
    a dictionary with lists as values, but with subsampled indices
    based on the `indices` input

    Args:
        d (Dict[str, Sequence[Any]]): Dictionary of aligned value sequences to summarize or
            select by index.
        indices (Sequence[int]): Indices selecting entries in the corresponding trajectory,
            action, or value collection.
        keys_to_ignore (Sequence[str]): Dictionary field names to select, validate, or
            exclude from the operation. Defaults to ``()``.

    Returns:
        Dict[str, Any]: Takes in a dictionary with lists as values, and returns a dictionary
            with lists as values, but with subsampled indices based on the `indices` input
    """
    assert all(isinstance(v, Iterable) for v in d.values())
    new_d = {}
    for k, v in d.items():
        if k in keys_to_ignore:
            continue
        new_d[k] = np.take(d[k], indices)
    return new_d


def profile(fnc: Callable[..., Any]) -> Callable[..., Any]:
    """A decorator that uses cProfile to profile a function (from https://osf.io/upav8/)

    Args:
        fnc (Callable[..., Any]): Callable wrapped by the profiling helper; its arguments
            and result are forwarded. Accepted for interface compatibility; this
            implementation does not read it directly.

    Returns:
        Callable[..., Any]: Wrapper forwarding all arguments and returning the wrapped
            callable result after printing profiling statistics.
    """

    def inner(*args: Any, **kwargs: Any) -> Any:
        """Execute the wrapped call, print cumulative profiling statistics, and return its result.

        Args:
            args (Any): Additional positional arguments forwarded to the wrapped implementation.
            kwargs (Any): Additional named options forwarded to the wrapped implementation or
                configuration builder.

        Returns:
            Any: Deserialized payload or wrapped callback/property result; the caller determines
                its concrete type.
        """
        pr = cProfile.Profile()
        pr.enable()
        retval = fnc(*args, **kwargs)
        pr.disable()
        s = io.StringIO()
        ps = pstats.Stats(pr, stream=s).sort_stats("cumulative")
        ps.print_stats()
        print(s.getvalue())
        return retval

    return inner


def read_layout_dict(layout_name: str) -> Dict[str, Any]:
    """Evaluate the named bundled .layout file into its layout-parameter dictionary.

    Args:
        layout_name (str): Named layout, object, ingredient state, or sprite variant
            selected by this operation.

    Returns:
        Dict[str, Any]: Deserialized dictionary containing the saved data or layout
            parameters.
    """
    return load_dict_from_file(os.path.join(LAYOUTS_DIR, layout_name + ".layout"))


class classproperty(property):
    """Descriptor that evaluates a getter on the owning class rather than an instance."""

    def __get__(self, cls, owner: Type[Any]) -> Any:
        """Bind the getter as a class method and return its computed value.

        Args:
            owner (Type[Any]): Class through which the class-level property descriptor is
                accessed.

        Returns:
            Any: Deserialized payload or wrapped callback/property result; the caller determines
                its concrete type.
        """
        return classmethod(self.fget).__get__(None, owner)()


class OvercookedException(Exception):
    """Base exception type for errors specific to the Overcooked implementation."""

    pass


def is_iterable(obj: ObjectState) -> bool:
    """Return whether the object implements the collections Iterable interface.

    Args:
        obj (ObjectState): Counter, held, or soup object manipulated by the transition or
            rendering rule.

    Returns:
        bool: whether the object implements the collections Iterable interface.
    """
    return isinstance(obj, Iterable)
