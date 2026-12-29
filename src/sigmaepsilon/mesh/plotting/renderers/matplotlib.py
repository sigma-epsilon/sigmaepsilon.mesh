"""
The renderers of matplotlib, for 1D and 2D cells, on 2D or 3D axes.

A cell is drawn along its outline: the nodes on the boundary of its master element,
in order around it, so cells of any order are drawn with straight segments between
their nodes. 3D cells can't be drawn with matplotlib.
"""

from functools import lru_cache
from types import NoneType
from typing import Any

import numpy as np
from numpy import ndarray

from ...data.blockconfig import Style
from ..registry import Renderer, register_renderer

__all__ = ["outline", "MatplotlibLines", "MatplotlibSurfaces"]


@lru_cache(maxsize=None)
def outline(geometry: type) -> tuple[int, ...]:
    """
    Returns the indices of the nodes of a cell along its outline: the nodes of a 1D
    cell from one end to the other, the nodes on the boundary of a 2D cell around
    it, counterclockwise in the master element.

    Example
    -------
    >>> from sigmaepsilon.mesh.cells import L3, Q9, T6
    >>> from sigmaepsilon.mesh.plotting.renderers.matplotlib import outline
    >>> outline(L3.Geometry)
    (0, 1, 2)
    >>> outline(Q9.Geometry)
    (0, 4, 1, 5, 2, 6, 3, 7)
    >>> outline(T6.Geometry)
    (0, 3, 1, 4, 2, 5)
    """
    points = np.atleast_2d(np.asarray(geometry.master_coordinates(), dtype=float))
    if geometry.number_of_spatial_dimensions == 1:
        return tuple(int(i) for i in np.argsort(points.reshape(-1)))
    points = points[:, :2]
    corners = _hull(points)
    boundary = [
        i
        for i, p in enumerate(points)
        if any(
            _on_segment(p, points[a], points[b])
            for a, b in zip(corners, corners[1:] + corners[:1])
        )
    ]
    center = points[boundary].mean(axis=0)
    angles = [np.arctan2(*(points[i] - center)[::-1]) for i in boundary]
    order = [boundary[i] for i in np.argsort(angles)]
    start = order.index(min(order))
    return tuple(int(i) for i in order[start:] + order[:start])


def _hull(points: ndarray) -> list[int]:
    """The corners of the convex hull of 2D points (monotone chain)."""
    ids = sorted(range(len(points)), key=lambda i: tuple(points[i]))

    def half(sequence):
        chain: list[int] = []
        for i in sequence:
            while (
                len(chain) >= 2
                and _cross(points[chain[-2]], points[chain[-1]], points[i]) <= 1e-12
            ):
                chain.pop()
            chain.append(i)
        return chain

    lower, upper = half(ids), half(reversed(ids))
    return lower[:-1] + upper[:-1]


def _cross(o: ndarray, a: ndarray, b: ndarray) -> float:
    return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))


def _on_segment(p: ndarray, a: ndarray, b: ndarray) -> bool:
    if abs(_cross(a, b, p)) > 1e-9:
        return False
    return bool(
        np.all(p >= np.minimum(a, b) - 1e-9) and np.all(p <= np.maximum(a, b) + 1e-9)
    )


def _cells(block: Any) -> ndarray:
    """The coordinates of the nodes of the cells along their outlines."""
    cells = block.celldata
    coords = cells.source_coords()
    topo = cells.topology().to_numpy()[:, list(outline(cells.Geometry))]
    return coords[topo]


def _is_3d(figure: Any) -> bool:
    return getattr(figure, "name", None) == "3d"


def _values(block: Any, scalars: Any) -> ndarray | NoneType:
    """Values per cell, from the name of a user field of the cells."""
    cells = block.celldata
    if isinstance(scalars, str) and scalars in cells.data:
        return np.asarray(cells.data[scalars], dtype=float).reshape(len(cells), -1)[
            :, 0
        ]
    return None


@register_renderer("matplotlib", dim=1)
class MatplotlibLines(Renderer):
    """
    Draws 1D cells as lines, with ``color``, ``line_width``, ``opacity`` and
    ``cmap``. The keyword arguments of the call go to the
    :class:`~matplotlib.collections.LineCollection`.
    """

    def render(
        self, block: Any, style: Style, figure: Any, *, scalars: Any = None, **kwargs
    ) -> Any:
        """Adds the cells of `block` to the axes `figure`."""
        segments = _cells(block)
        params: dict[str, Any] = {"alpha": style.opacity}
        values = _values(block, scalars)
        if values is not None:
            params["array"] = values
            params["cmap"] = style.cmap
        elif style.color is not None:
            params["colors"] = style.color
        if style.line_width is not None:
            params["linewidths"] = style.line_width
        params.update(style.backend_options.get("matplotlib", {}))
        params.update(kwargs)
        if _is_3d(figure):
            from mpl_toolkits.mplot3d.art3d import Line3DCollection

            collection = Line3DCollection(segments, **params)
        else:
            from matplotlib.collections import LineCollection

            collection = LineCollection(segments[..., :2], **params)
        figure.add_collection(collection)
        return collection


@register_renderer("matplotlib", dim=2)
class MatplotlibSurfaces(Renderer):
    """
    Draws 2D cells as polygons, with ``color``, ``opacity``, ``cmap``,
    ``show_edges``, ``edge_color`` and ``edge_width``. The keyword arguments of the
    call go to the :class:`~matplotlib.collections.PolyCollection`.
    """

    def render(
        self, block: Any, style: Style, figure: Any, *, scalars: Any = None, **kwargs
    ) -> Any:
        """Adds the cells of `block` to the axes `figure`."""
        polygons = _cells(block)
        params: dict[str, Any] = {"alpha": style.opacity}
        values = _values(block, scalars)
        if values is not None:
            params["array"] = values
            params["cmap"] = style.cmap
        else:
            params["facecolors"] = style.color or "lightgray"
        if style.show_edges:
            params["edgecolors"] = style.edge_color or "black"
            if style.edge_width is not None:
                params["linewidths"] = style.edge_width
        else:
            params["edgecolors"] = "none"
        params.update(style.backend_options.get("matplotlib", {}))
        params.update(kwargs)
        if _is_3d(figure):
            from mpl_toolkits.mplot3d.art3d import Poly3DCollection

            collection = Poly3DCollection(polygons, **params)
        else:
            from matplotlib.collections import PolyCollection

            collection = PolyCollection(polygons[..., :2], **params)
        figure.add_collection(collection)
        return collection
