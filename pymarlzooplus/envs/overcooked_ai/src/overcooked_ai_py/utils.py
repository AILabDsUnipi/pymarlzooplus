"""Serialization, trajectory aggregation, grid arithmetic, and profiling helpers for Overcooked."""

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

import numpy as np

from pymarlzooplus.envs.overcooked_ai.src.overcooked_ai_py.static import LAYOUTS_DIR

# I/O


def save_pickle(data, filename):
    """Serialize data with the highest pickle protocol, appending .pickle when absent."""
    with open(fix_filetype(filename, ".pickle"), "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(filename):
    """Deserialize a trusted pickle file, appending .pickle when absent."""
    with open(fix_filetype(filename, ".pickle"), "rb") as f:
        return pickle.load(f)


def load_dict_from_file(filepath):
    """Evaluate the Python expression stored in a trusted dictionary or layout file."""
    with open(filepath, "r") as f:
        return eval(f.read())


def save_dict_to_file(dic, filename):
    """Write a shallow dictionary conversion as a Python literal in a .txt file."""
    dic = dict(dic)
    with open(fix_filetype(filename, ".txt"), "w") as f:
        f.write(str(dic))


def load_dict_from_txt(filename):
    """Read a trusted dictionary literal, appending .txt when absent."""
    return load_dict_from_file(fix_filetype(filename, ".txt"))


def save_as_json(data, filename):
    """Serialize data to a .json file and return the original filename argument."""
    with open(fix_filetype(filename, ".json"), "w") as outfile:
        json.dump(data, outfile)
    return filename


def load_from_json(filename):
    """Decode JSON data from a filename with an optional .json suffix."""
    with open(fix_filetype(filename, ".json"), "r") as json_file:
        return json.load(json_file)


def iterate_over_json_files_in_dir(dir_path):
    """Return a list of .json paths directly inside the directory, without recursion."""
    pathlist = Path(dir_path).glob("*.json")
    return [str(path) for path in pathlist]


def fix_filetype(path, filetype):
    """Append the requested suffix unless the path already ends with it."""
    if path[-len(filetype) :] == filetype:
        return path
    else:
        return path + filetype


def generate_temporary_file_path(file_name=None, prefix="", suffix="", extension=""):
    """Build a path in the temporary directory without creating the file.

    A UUID supplies the filename when omitted; prefix, suffix, and extension are then applied.
    """
    if file_name is None:
        file_name = str(uuid.uuid1())
    if extension and not extension.startswith("."):
        extension = "." + extension
    file_name = prefix + file_name + suffix + extension
    return os.path.join(tempfile.gettempdir(), file_name)


# MDP


def cumulative_rewards_from_rew_list(rews):
    """Return the reward accumulated strictly before each timestep.

    The first entry is zero; entry t sums rews[:t] so HUD scores align with pre-action states.
    """
    # A recorded state precedes its transition reward, so the cumulative score excludes reward t.
    return [sum(rews[:t]) for t in range(len(rews))]


# Gridworld


def manhattan_distance(pos1, pos2):
    """Returns manhattan distance between two points in (x, y) format"""
    return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])


def pos_distance(pos0, pos1):
    """Return the signed coordinate displacement pos0 - pos1 as a tuple."""
    return tuple(np.array(pos0) - np.array(pos1))


# Randomness


def rnd_uniform(low, high):
    """Draw a continuous uniform sample, returning the bound itself for a degenerate interval."""
    if low == high:
        return low
    return np.random.uniform(low, high)


def rnd_int_uniform(low, high):
    """Draw an integer uniformly from the inclusive interval [low, high]."""
    if low == high:
        return low
    return np.random.choice(range(low, high + 1))


# Statistics


def std_err(lst):
    """Computes the standard error"""
    sd = np.std(lst)
    n = len(lst)
    return sd / np.sqrt(n)


def mean_and_std_err(lst):
    "Mean and standard error of the list"
    mu = np.mean(lst)
    return mu, std_err(lst)


# Other utils


def dict_mean_and_std_err(d):
    """Map each dictionary key to the mean and standard error of its iterable value."""
    assert all(isinstance(v, Iterable) for v in d.values())
    result = {}
    for k, v in d.items():
        result[k] = mean_and_std_err(v)
    return result


def append_dictionaries(dictionaries):
    """
    Append many dictionaries with numbers as values into one dictionary with lists as values.

    {a: 1, b: 2}, {a: 3, b: 0}  ->  {a: [1, 3], b: [2, 0]}
    """
    assert all(set(d.keys()) == set(dictionaries[0].keys()) for d in dictionaries), (
        "All key sets are the same across all dicts"
    )
    final_dict = defaultdict(list)
    for d in dictionaries:
        for k, v in d.items():
            final_dict[k].append(v)
    return dict(final_dict)


def merge_dictionaries(dictionaries):
    """
    Merge many dictionaries by extending them to one another.
    {a: [1, 7], b: [2, 5]}, {a: [3], b: [0]}  ->  {a: [1, 7, 3], b: [2, 5, 0]}
    """
    assert all(set(d.keys()) == set(dictionaries[0].keys()) for d in dictionaries), (
        "All key sets are the same across all dicts"
    )
    final_dict = defaultdict(list)
    for d in dictionaries:
        for k, v in d.items():
            final_dict[k].extend(v)
    return dict(final_dict)


def rm_idx_from_dict(d, idx):
    """
    Takes in a dictionary with lists as values, and returns
    a dictionary with lists as values, but containing
    only the desired index

    NOTE: this is a MUTATING METHOD, returns the POPPED IDX
    """
    assert all(isinstance(v, Iterable) for v in d.values())
    new_d = {}
    for k, v in d.items():
        new_d[k] = [d[k].pop(idx)]
    return new_d


def take_indexes_from_dict(d, indices, keys_to_ignore=()):
    """
    Takes in a dictionary with lists as values, and returns
    a dictionary with lists as values, but with subsampled indices
    based on the `indices` input
    """
    assert all(isinstance(v, Iterable) for v in d.values())
    new_d = {}
    for k, v in d.items():
        if k in keys_to_ignore:
            continue
        new_d[k] = np.take(d[k], indices)
    return new_d


def profile(fnc):
    """A decorator that uses cProfile to profile a function (from https://osf.io/upav8/)"""

    def inner(*args, **kwargs):
        """Execute the wrapped call, print cumulative profiling statistics, and return its result."""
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


def read_layout_dict(layout_name):
    """Evaluate the named bundled .layout file into its layout-parameter dictionary."""
    return load_dict_from_file(os.path.join(LAYOUTS_DIR, layout_name + ".layout"))


class classproperty(property):
    """Descriptor that evaluates a getter on the owning class rather than an instance."""

    def __get__(self, cls, owner):
        """Bind the getter as a class method and return its computed value."""
        return classmethod(self.fget).__get__(None, owner)()


class OvercookedException(Exception):
    """Base exception type for errors specific to the Overcooked implementation."""

    pass


def is_iterable(obj):
    """Return whether the object implements the collections Iterable interface."""
    return isinstance(obj, Iterable)
