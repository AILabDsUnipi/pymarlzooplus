"""Bundled multi-agent particle-world scenarios package.

Package initialization exposes the environment's public objects or registers its supported
variants.
"""

import imp
import os.path as osp


def load(name):
    """Load the requested bundled scenario file as a Python module."""
    pathname = osp.join(osp.dirname(__file__), name)
    return imp.load_source("", pathname)
