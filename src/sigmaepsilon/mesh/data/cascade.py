"""
Methods of a block that cascade over its subtree.

A cascading method is written for one cell block and called on any block of a mesh:
the decorator walks the blocks with cells below it, in tree order, and combines the
results of the blocks.
"""

import inspect
from types import NoneType
from typing import Any, Callable, Hashable, Iterable

import awkward as ak
import numpy as np
from numpy import ndarray

from sigmaepsilon.math.linalg.sparse import JaggedArray

from ..topoarray import TopologyArray

__all__ = ["cascade", "jagged_rows", "REDUCERS"]


def _concat(results: list) -> ndarray:
    if len(results) == 0:
        return np.zeros(0, dtype=float)
    return np.concatenate([np.asarray(r) for r in results])


def _sum(results: list) -> float:
    return float(sum(np.nansum(r) for r in results))


def _count(results: list) -> int:
    return int(sum(results))


def _ragged(results: list) -> ndarray | JaggedArray:
    """
    Stacks per-block arrays of shape `(n, k, ...)`, where `k` may differ between the
    blocks: a NumPy array if it doesn't, a `JaggedArray` of type `n * var * ...`
    otherwise.
    """
    results = [np.asarray(r) for r in results]
    if len(results) == 0:
        return np.zeros((0, 0), dtype=float)
    if len(set(r.shape[1:] for r in results)) == 1:
        return np.concatenate(results)
    return jagged_rows(results)


def _topology(results: list) -> TopologyArray:
    results = [np.asarray(r, dtype=int) for r in results]
    if len(results) == 0:
        return TopologyArray(np.zeros((0, 0), dtype=int))
    if len(set(r.shape[1] for r in results)) == 1:
        return TopologyArray(np.concatenate(results))
    return TopologyArray(*results)


REDUCERS: dict[str, Callable[[list], Any]] = {
    "concat": _concat,
    "sum": _sum,
    "count": _count,
    "ragged": _ragged,
    "topology": _topology,
}
"""The ways to combine the results of the blocks, by name."""


def jagged_rows(arrays: Iterable[ndarray]) -> JaggedArray:
    """
    Stacks arrays of shape `(n_i, k_i, *trailing)` with the same trailing shape into
    a `JaggedArray` of type `n * var * trailing`: offsets over one regular array.
    """
    arrays = [np.asarray(a) for a in arrays]
    trailing = arrays[0].shape[2:]
    widths = np.concatenate(
        [np.full(len(a), a.shape[1], dtype=np.int64) for a in arrays]
    )
    offsets = np.zeros(len(widths) + 1, dtype=np.int64)
    np.cumsum(widths, out=offsets[1:])
    flat = np.concatenate([a.reshape(-1, *trailing) for a in arrays])
    content = ak.contents.NumpyArray(flat)
    layout = ak.contents.ListOffsetArray(ak.index.Index64(offsets), content)
    return JaggedArray(wrap=ak.Array(layout), force_numpy=False)


def _cache_key(name: str, block: Any, args: tuple, kwargs: dict) -> Hashable | NoneType:
    key = (name, id(block), args, tuple(sorted(kwargs.items())))
    try:
        hash(key)
    except TypeError:
        return None
    return key


def _copy(result: Any) -> Any:
    return result.copy() if isinstance(result, ndarray) else result


def _copy_metadata(method: Callable, fn: Callable) -> None:
    # Like `functools.wraps`, but the signature gets the keywords `blocktype` and
    # `deep` of the walk, and there is no `__wrapped__`: linters and the docs then
    # see the signature of the method, not the one of the function of a block.
    for name in ("__module__", "__name__", "__qualname__", "__doc__"):
        setattr(method, name, getattr(fn, name))
    method.__dict__.update(fn.__dict__)
    signature = inspect.signature(fn)
    params = list(signature.parameters.values())
    var_keyword = [p for p in params if p.kind is p.VAR_KEYWORD]
    params = [p for p in params if p.kind is not p.VAR_KEYWORD]
    walk = [
        inspect.Parameter("blocktype", inspect.Parameter.KEYWORD_ONLY, default=None),
        inspect.Parameter("deep", inspect.Parameter.KEYWORD_ONLY, default=True),
    ]
    method.__signature__ = signature.replace(parameters=params + walk + var_keyword)


def cascade(reduce: str = "concat") -> Callable[[Callable], Callable]:
    """
    Makes a method of a cell block cascade over the subtree of a mesh.

    The decorated function is the method for one block with cells: it gets the
    block as `self`. The method it returns walks `self.cellblocks(inclusive=True)`
    in tree order, calls the function on each block and combines the results with
    `reduce`:

    - ``"concat"``: one row per cell, concatenated,
    - ``"sum"``: the sum of the values, ignoring `NaN`,
    - ``"count"``: the sum of the integers,
    - ``"ragged"``: rows of a varying length, stacked into a `JaggedArray` if the
      lengths differ between the blocks,
    - ``"topology"``: rows of point ids, stacked into a `TopologyArray`.

    The method takes the filter arguments of `cellblocks()` as keywords
    (`blocktype` and `deep`) and passes the others to the function. While the mesh
    is locked, its results are cached, until the mesh is unlocked or the data of a
    block changes.

    Parameters
    ----------
    reduce: str, Optional
        The name of the reduction, a key of `REDUCERS`. Default is ``"concat"``.

    Examples
    --------
    A package registers its own cascading method on a subclass of `PolyData`:

    >>> import numpy as np
    >>> from sigmaepsilon.mesh import PolyData, PointData
    >>> from sigmaepsilon.mesh.cells import L2
    >>> from sigmaepsilon.mesh.data.cascade import cascade
    >>> class Mesh(PolyData):
    ...     label = "CascadeExampleMesh"
    ...     @cascade(reduce="sum")
    ...     def number_of_nodes_of_cells(self) -> int:
    ...         return self.celldata.connectivity.size
    >>> x = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]])
    >>> mesh = Mesh(PointData(x=x))
    >>> mesh["A"] = Mesh(L2(topology=np.array([[0, 1]]), A=1.0))
    >>> mesh["B"] = Mesh(L2(topology=np.array([[1, 2], [0, 2]]), A=1.0))
    >>> mesh.number_of_nodes_of_cells()
    6.0
    """
    if reduce not in REDUCERS:
        raise ValueError(f"'reduce' must be one of {list(REDUCERS)}, got {reduce!r}")
    reducer = REDUCERS[reduce]

    def decorator(fn: Callable) -> Callable:
        name = fn.__qualname__

        def method(self, *args, blocktype: Any = None, deep: bool = True, **kwargs):
            def compute() -> Any:
                blocks = self.cellblocks(inclusive=True, blocktype=blocktype, deep=deep)
                return reducer([fn(b, *args, **kwargs) for b in blocks])

            key = _cache_key(name, self, (blocktype, deep) + args, kwargs)
            if key is None:
                return compute()
            return _copy(self._cached(key, compute))

        _copy_metadata(method, fn)
        method.__cascade__ = reduce
        return method

    return decorator
