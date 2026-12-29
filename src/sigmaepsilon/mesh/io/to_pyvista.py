"""
The export of meshes to PyVista.
"""

# the export reads the internals of the data classes of the package
# pylint: disable=protected-access
# the names of PyVista are used only after `_check_pyvista`
# pylint: disable=possibly-used-before-assignment

from typing import Any, Optional, Union

import numpy as np
from numpy import ndarray

from ..config import __haspyvista__
from ..helpers import exporters
from ..utils.topology.nodeorder import topology_to_vtk

if __haspyvista__:
    import pyvista as pv

    from ..vtkutils import mesh_to_UnstructuredGrid as mesh_to_vtk
    from .to_vtk import to_vtk

__all__ = ["to_pv"]


def _check_pyvista() -> None:
    if not __haspyvista__:  # pragma: no cover
        raise ImportError(
            "You need PyVista for this. Install it with 'pip install pyvista'. "
            "You may also need to restart your kernel and reload the package."
        )


def _set_scalars(grid: Any, obj: Any, scalars: Any) -> None:
    if isinstance(scalars, str):
        if scalars in grid.point_data:
            grid.point_data.active_scalars_name = scalars
        elif scalars in grid.cell_data:
            grid.cell_data.active_scalars_name = scalars
        else:
            raise KeyError(
                f"{scalars!r} is no field that every block of the subtree has"
            )
        return
    scalars = np.asarray(scalars)
    n_points = sum(len(pb.pointdata) for pb in obj.root.pointblocks(inclusive=True))
    if len(scalars) == n_points:
        grid.point_data["scalars"] = scalars[_point_ids(obj)]
    elif len(scalars) == grid.n_cells:
        grid.cell_data["scalars"] = scalars
    else:
        raise ValueError(
            f"scalars must have a value for each of the {n_points} points of the "
            f"mesh or each of the {grid.n_cells} cells of the subtree, got "
            f"{len(scalars)}"
        )


def to_pv(
    obj: Any,
    multiblock: bool = False,
    scalars: Optional[Union[str, ndarray]] = None,
) -> Any:
    """
    Returns the cells of a mesh, or of the subtree of a block, as a `PyVista`
    object, see :func:`~sigmaepsilon.mesh.io.to_vtk.to_vtk` for what it holds.

    .. versionchanged:: 4.0.0
        One grid of the subtree instead of a list of grids of its blocks, with
        the fields; the `deepcopy` keyword is removed, the arrays are copied.

    Parameters
    ----------
    obj: :class:`~sigmaepsilon.mesh.PolyData`
        The mesh, or a block of a mesh.
    multiblock: bool, Optional
        If True, a `pyvista.MultiBlock` with a grid for each cell block, named
        by the path of the block. Default is False.
    scalars: str or numpy.ndarray, Optional
        The name of a field of the grid to make the active scalars, or values
        for each point of the mesh (``mesh.root.coords()``) or each cell of the
        subtree, stored as ``"scalars"``. Not with `multiblock`. Default is
        None.

    Returns
    -------
    pyvista.UnstructuredGrid or pyvista.MultiBlock

    Examples
    --------
    >>> import numpy as np
    >>> from sigmaepsilon.mesh import PolyData, PointData
    >>> from sigmaepsilon.mesh.cells import T3
    >>> x = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
    >>> mesh = PolyData(PointData(x=x))
    >>> mesh["A"] = PolyData(T3(topology=np.array([[0, 1, 2]]), t=1.0))
    >>> mesh["B"] = PolyData(T3(topology=np.array([[1, 3, 2]]), t=1.0))
    >>> grid = mesh.to_pv(scalars=x[:, 0])
    >>> grid.n_cells, grid.n_points, grid.point_data["scalars"].tolist()
    (2, 4, [0.0, 1.0, 0.0, 1.0])
    """
    _check_pyvista()
    if multiblock:
        if scalars is not None:
            raise TypeError("scalars can't be given with multiblock=True")
        return pv.wrap(to_vtk(obj, multiblock=True))
    grid = pv.wrap(to_vtk(obj))
    if scalars is not None:
        _set_scalars(grid, obj, scalars)
    return grid


def _point_ids(obj: Any) -> ndarray:
    """The global ids of the points the cells of the subtree use, sorted."""
    return np.unique(
        np.concatenate(
            [
                np.asarray(b.source().pointdata.id)[b.celldata.connectivity].ravel()
                for b in obj.cellblocks(inclusive=True)
            ]
        )
    )


def block_datasets(
    obj: Any,
    deepcopy: bool = False,
    scalars: Optional[Union[str, ndarray]] = None,
) -> list:
    """
    Returns a dataset for each cell block of the subtree, each with the points
    its cells use, and the data of `scalars` (a field name or values for the
    points of the source) as ``scalars`` or under its name. Used by the
    plotting layer, which draws each block with its own style.
    """
    _check_pyvista()
    result = []
    for block, c, t, d in obj._detach_block_data_(scalars):
        vtk_cell_id = block.celltype.Geometry.vtk_cell_id
        t = topology_to_vtk(block.celltype.Geometry, t)
        dataset = pv.wrap(mesh_to_vtk(c, t, vtk_cell_id, deepcopy))
        if isinstance(d, ndarray):
            dataset[scalars if isinstance(scalars, str) else "scalars"] = d
        result.append(dataset)
    return result


exporters["PyVista"] = to_pv
