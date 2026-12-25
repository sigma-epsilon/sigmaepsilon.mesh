"""
The order of the nodes of cells in VTK and meshio.

A cell type may store its nodes in another order than VTK, which meshio also
follows. Its geometry then declares ``vtk_node_order``, the positions of its nodes
in the VTK order: the VTK topology is ``topology[:, vtk_node_order]``.
"""

from typing import Any, Optional

import numpy as np
from numpy import ndarray

__all__ = ["vtk_node_order", "topology_to_vtk", "topology_from_vtk"]


def vtk_node_order(geometry: Any) -> Optional[ndarray]:
    """
    Returns the positions of the nodes of a cell in the VTK order, or None if the
    order of the cell type is the one of VTK.

    Parameters
    ----------
    geometry: CellGeometryProtocol
        The geometry of a cell type.

    Example
    -------
    >>> from sigmaepsilon.mesh.cells import L3
    >>> from sigmaepsilon.mesh.utils.topology.nodeorder import vtk_node_order
    >>> vtk_node_order(L3.Geometry).tolist()
    [0, 2, 1]
    """
    order = getattr(geometry, "vtk_node_order", None)
    if order is None:
        return None
    order = np.asarray(order, dtype=int)
    nNE = getattr(geometry, "number_of_nodes", len(order))
    if order.shape != (nNE,) or not np.array_equal(np.sort(order), np.arange(nNE)):
        raise ValueError(
            f"'vtk_node_order' must be a permutation of the {nNE} nodes of the cell, "
            f"got {order.tolist()}."
        )
    return order


def topology_to_vtk(geometry: Any, topology: ndarray) -> ndarray:
    """
    Returns a topology of a cell type in the node order of VTK and meshio.

    Parameters
    ----------
    geometry: CellGeometryProtocol
        The geometry of the cell type.
    topology: numpy.ndarray
        A 2d array of node indices, one row per cell.

    Example
    -------
    >>> import numpy as np
    >>> from sigmaepsilon.mesh.cells import L3
    >>> from sigmaepsilon.mesh.utils.topology.nodeorder import topology_to_vtk
    >>> topology_to_vtk(L3.Geometry, np.array([[0, 1, 2]])).tolist()
    [[0, 2, 1]]
    """
    order = vtk_node_order(geometry)
    if order is None:
        return topology
    return np.ascontiguousarray(np.asarray(topology)[:, order])


def topology_from_vtk(geometry: Any, topology: ndarray) -> ndarray:
    """
    Returns a topology in the node order of VTK and meshio in the node order of a
    cell type. It is the inverse of :func:`topology_to_vtk`.

    Parameters
    ----------
    geometry: CellGeometryProtocol
        The geometry of the cell type.
    topology: numpy.ndarray
        A 2d array of node indices, one row per cell.

    Example
    -------
    >>> import numpy as np
    >>> from sigmaepsilon.mesh.cells import L3
    >>> from sigmaepsilon.mesh.utils.topology.nodeorder import topology_from_vtk
    >>> topology_from_vtk(L3.Geometry, np.array([[0, 2, 1]])).tolist()
    [[0, 1, 2]]
    """
    order = vtk_node_order(geometry)
    if order is None:
        return topology
    return np.ascontiguousarray(np.asarray(topology)[:, np.argsort(order)])
