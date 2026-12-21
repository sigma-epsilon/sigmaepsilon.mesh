"""
Helpers for copying and pickling the data classes.

The data classes return their state with `__getstate__` and restore it with
`__setstate__`. Both `pickle` and `deepcopy` are built on these two methods.
"""

from copy import deepcopy
from types import NoneType
from typing import Any, TypeVar

import numpy as np

from sigmaepsilon.math.linalg import ReferenceFrame

T = TypeVar("T")

__all__ = ["deepcopy_from_state", "frame_to_state", "frame_from_state"]


def deepcopy_from_state(obj: T, memo: dict) -> T:
    """
    Returns a deep copy of an object that implements `__getstate__` and
    `__setstate__`.

    The data classes have to define `__deepcopy__` using this function, because
    some of them forward unknown attributes to the wrapped Awkward array, and
    `deepcopy` would find the implementation of that.
    """
    cls = type(obj)
    result = cls.__new__(cls)
    memo[id(obj)] = result
    result.__setstate__(deepcopy(obj.__getstate__(), memo))
    return result


def frame_to_state(frame: ReferenceFrame | NoneType) -> dict[str, Any] | NoneType:
    """
    Returns what is necessary to rebuild a frame. Frames can't be pickled, because
    they hold weak references to the vectors and tensors defined in them.
    """
    if frame is None:
        return None

    origo = getattr(frame, "_origo", None)

    return {
        "class": type(frame),
        "axes": np.array(frame.axes),
        "name": getattr(frame, "_name", None),
        "origo": None if origo is None else np.array(origo),
    }


def frame_from_state(state: dict[str, Any] | NoneType) -> ReferenceFrame | NoneType:
    """
    Rebuilds a frame from the output of :func:`frame_to_state`.
    """
    if state is None:
        return None

    frame = state["class"](state["axes"])
    frame._name = state["name"]

    if state["origo"] is not None:
        frame._origo = state["origo"]

    return frame
