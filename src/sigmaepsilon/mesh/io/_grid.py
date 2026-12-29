"""
The arrays of an unstructured grid of VTK for a set of cell blocks: the points their
cells use, in the frame of the root, the cells with the node order and the cell type
of VTK, and the fields every block has.
"""

# the grid reads the internals of the data classes of the package
# pylint: disable=protected-access

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy import ndarray

from ..utils.topology.nodeorder import topology_to_vtk

__all__ = ["GridArrays", "grid_arrays"]


@dataclass
class GridArrays:
    """The arrays of a grid, see :func:`grid_arrays`."""

    points: ndarray
    offsets: ndarray
    connectivity: ndarray
    celltypes: ndarray
    point_data: dict[str, ndarray] = field(default_factory=dict)
    cell_data: dict[str, ndarray] = field(default_factory=dict)
    # the global ids of the points, one per row of `points`
    point_ids: ndarray | None = None


def _common_fields(holders: list, location: str | None) -> list[str]:
    """
    The user fields that every holder has, with the same spec, and one value per
    item (per point, or per cell for cell data).
    """
    names = None
    for holder in holders:
        store = holder._store
        here = {
            name: store.spec(name, False)
            for name in store.names(False)
            if store.spec(name, False).location == location
        }
        if names is None:
            names = here
        else:
            names = {
                n: s
                for n, s in names.items()
                if n in here
                and (s.kind, s.dtype, s.shape)
                == (here[n].kind, here[n].dtype, here[n].shape)
            }
    return list(names or {})


def _vtk_values(value: ndarray) -> ndarray:
    value = np.asarray(value)
    if value.dtype == bool:
        value = value.astype(np.uint8)
    if value.ndim > 2:
        value = value.reshape(len(value), -1)
    return np.ascontiguousarray(value)


def grid_arrays(mesh: Any, blocks: list) -> GridArrays:
    """
    Returns the arrays of one grid of the cells of `blocks`, cell blocks of `mesh`
    in tree order.

    The points are those the cells use, in the order of their global ids, given in
    the frame of the root. The fields are the user fields that every block has with
    the same spec: fields of the cells with a value per cell, and fields of the
    points with a value per point.
    """
    root = mesh.root
    frame = root.frame
    pointblocks = list(root.pointblocks(inclusive=True))
    coords = np.vstack([pb.pointdata.pointcloud().show(frame) for pb in pointblocks])

    topologies, celltypes = [], []
    for block in blocks:
        cells = block.celldata
        local = topology_to_vtk(block.celltype.Geometry, cells.connectivity)
        ids = block.source().pointdata.id  # the global ids of the source points
        topologies.append(np.asarray(ids)[local])
        celltypes.append(
            np.full(len(cells), block.celltype.Geometry.vtk_cell_id, dtype=np.uint8)
        )

    sizes = np.concatenate([np.full(len(t), t.shape[1]) for t in topologies])
    flat = np.concatenate([t.ravel() for t in topologies]).astype(np.int64)
    used, connectivity = np.unique(flat, return_inverse=True)
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)

    result = GridArrays(
        points=np.ascontiguousarray(coords[used], dtype=np.float64),
        offsets=offsets,
        connectivity=connectivity.astype(np.int64),
        celltypes=np.concatenate(celltypes),
        point_ids=used,
    )

    cell_holders = [block.celldata for block in blocks]
    for name in _common_fields(cell_holders, "cell"):
        values = np.concatenate([np.asarray(h.data[name]) for h in cell_holders])
        result.cell_data[name] = _vtk_values(values)

    point_holders = [pb.pointdata for pb in pointblocks]
    for name in _common_fields(point_holders, None):
        values = np.concatenate([np.asarray(h.data[name]) for h in point_holders])
        result.point_data[name] = _vtk_values(values[used])
    return result
