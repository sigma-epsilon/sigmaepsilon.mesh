import warnings
from typing import Optional

import numpy as np
from meshio import Mesh as MeshioMesh

from sigmaepsilon.core.warning import SigmaEpsilonWarning

from ..data import PolyData, PointData, CellData
from ..space import CartesianFrame

from ..helpers import meshio_to_celltype, importers
from ..utils.space import frames_of_surfaces, frames_of_lines
from ..utils.topology.nodeorder import topology_from_vtk

__all__ = ["from_meshio"]


def from_meshio(
    mesh: MeshioMesh, celltypes: Optional[dict[str, type[CellData]]] = None
) -> PolyData:
    """
    Returns a :class:`~sigmaepsilon.mesh.polydata.PolyData` instance from a :class:`meshio.Mesh` instance.

    Parameters
    ----------
    mesh: :class:`meshio.Mesh`
        The mesh to import.
    celltypes: dict[str, type], Optional
        The classes to use for the cells, by the type names of meshio (for example
        ``{"triangle": MyT3}``). The other cells get the cell types of
        `sigmaepsilon.mesh`. Default is None.

    .. note::
        See https://github.com/nschloe/meshio for formats supported by
        ``meshio``. Be sure to install ``meshio`` with ``pip install
        meshio`` if you wish to use it.
    """
    GlobalFrame = CartesianFrame(dim=3)

    coords = mesh.points
    pd = PointData(x=coords, frame=GlobalFrame)
    polydata = PolyData(pd)

    celltypes = {**meshio_to_celltype, **(celltypes or {})}

    for cb in mesh.cells:
        cd = None
        cbtype = cb.type
        celltype: CellData = celltypes.get(cbtype, None)
        if celltype:
            topo = topology_from_vtk(celltype.Geometry, np.array(cb.data, dtype=int))

            NDIM = celltype.Geometry.number_of_spatial_dimensions
            if NDIM == 1:
                frames = frames_of_lines(coords, topo)
            elif NDIM == 2:
                frames = frames_of_surfaces(coords, topo)
            elif NDIM == 3:
                frames = GlobalFrame

            cd = celltype(topology=topo, frames=frames)
            polydata[cbtype] = PolyData(cd)
        else:
            if cbtype != "vertex":  # pragma: no cover
                warnings.warn(
                    f"Cells of type '{cbtype}' are not supported here.",
                    SigmaEpsilonWarning,
                )

    return polydata


importers["meshio"] = from_meshio
