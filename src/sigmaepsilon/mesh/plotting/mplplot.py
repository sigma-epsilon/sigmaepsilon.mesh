"""
Plotting a mesh with matplotlib, for meshes of 1D and 2D cells.
"""

from types import NoneType
from typing import Any

import numpy as np

from ..config import __hasmatplotlib__
from .registry import blocks_to_draw, find_renderer

__all__ = ["mplplot"]


def mplplot(
    obj: Any,
    *,
    style: str = "default",
    ax: Any = None,
    figsize: tuple | NoneType = None,
    scalars: str | NoneType = None,
    cmap: str | NoneType = None,
    skip_unsupported: bool = False,
    **kwargs,
) -> Any:
    """
    Plots the 1D and 2D cells of a mesh with matplotlib, each block with its style
    resolved for matplotlib, and returns the axes.

    The axes are 3D if the points of the mesh are not in the plane z = 0, and the
    aspect ratio is equal. 3D cells can't be drawn with matplotlib: a mesh with them
    raises a ``ValueError``, unless `skip_unsupported` is ``True``.

    Parameters
    ----------
    obj: PolyData
        The mesh.
    style: str, Optional
        The name of a named style of the blocks (`config.named_styles`). Default is
        ``"default"``, the style of the blocks (`config.style`).
    ax: matplotlib.axes.Axes, Optional
        The axes to draw on. Default is None, which creates a figure.
    figsize: tuple, Optional
        The size of the figure, if one is created.
    scalars: str, Optional
        The name of a user field of the cells (one value per cell), which colours
        the cells of the blocks that have it, with the colour map of their style.
    cmap: str, Optional
        The colour map, for every block. Default is None, which leaves it to the
        style of the blocks.
    skip_unsupported: bool, Optional
        If ``True``, the blocks that matplotlib can't draw are left out. Default is
        ``False``.
    **kwargs
        Keyword arguments for the collections of matplotlib, for every block, after
        the translated style.

    Example
    -------
    >>> from sigmaepsilon.mesh import PolyData, PointData
    >>> from sigmaepsilon.mesh.cells import Q4
    >>> from sigmaepsilon.mesh.grid import grid
    >>> from sigmaepsilon.mesh.plotting import mplplot
    >>> coords, topo = grid(size=(2, 1), shape=(4, 2), eshape="Q4")
    >>> mesh = PolyData(PointData(x=coords), Q4(topology=topo))
    >>> mesh.config.style.color = "tab:blue"
    >>> ax = mplplot(mesh)
    >>> len(ax.collections)
    1
    """
    if not __hasmatplotlib__:  # pragma: no cover
        raise ImportError(
            "You need matplotlib for this. Install it with 'pip install matplotlib'."
        )
    import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel

    obj._check_named_style_(style)  # pylint: disable=protected-access
    blocks = blocks_to_draw(obj, "matplotlib", skip_unsupported)
    coords = np.vstack([b.celldata.source_coords() for b in blocks]) if blocks else None
    is_3d = (
        coords is not None
        and coords.shape[1] == 3
        and np.ptp(coords[:, 2]) > 1e-12 * max(np.ptp(coords), 1.0)
    )

    if ax is None:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(projection="3d" if is_3d else None)

    for block in blocks:
        resolved = block.resolved_style("matplotlib", style)
        if not resolved.visible:
            continue
        if cmap is not None:
            resolved.cmap = cmap
        renderer = find_renderer("matplotlib", type(block.celldata))
        renderer().render(block, resolved, ax, scalars=scalars, **kwargs)

    if coords is not None:
        lower, upper = coords.min(axis=0), coords.max(axis=0)
        if getattr(ax, "name", None) == "3d":
            ax.set_xlim(lower[0], upper[0])
            ax.set_ylim(lower[1], upper[1])
            ax.set_zlim(lower[2], upper[2])
            ax.set_box_aspect(np.maximum(upper - lower, 1e-12 * np.ptp(coords)))
        else:
            ax.autoscale_view()
            ax.set_aspect("equal")
    return ax
