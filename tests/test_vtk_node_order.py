"""
The order of the nodes of the cell types against the one of VTK and meshio (#189).
"""

import numpy as np
import pytest

from sigmaepsilon.mesh import PolyData, PointData, CartesianFrame
from sigmaepsilon.mesh.config import __hasvtk__, __haspyvista__
import sigmaepsilon.mesh.cells as cells
from sigmaepsilon.mesh.cells import L3
from sigmaepsilon.mesh.utils.topology.nodeorder import (
    vtk_node_order,
    topology_to_vtk,
    topology_from_vtk,
)

CELL_TYPES = sorted(
    {
        cls
        for cls in (getattr(cells, name) for name in cells.__all__)
        if getattr(cls, "Geometry", None) is not None
        and cls.Geometry.vtk_cell_id is not None
    },
    key=lambda cls: cls.label,
)


def _master_cell(celltype) -> PolyData:
    # one cell, with the nodes at their master coordinates, embedded in 3d
    master = np.atleast_2d(celltype.Geometry.master_coordinates().T).T
    x = np.zeros((len(master), 3))
    x[:, : master.shape[1]] = master
    frame = CartesianFrame(dim=3)
    topology = np.arange(len(master))[None, :]
    celldata = celltype(topology=topology, frames=frame)
    return PolyData(PointData(x=x, frame=frame), celldata)


def _the_grid(pvobj):
    return pvobj[0] if isinstance(pvobj, list) else pvobj


@pytest.mark.skipif(not __hasvtk__, reason="needs VTK")
@pytest.mark.parametrize("celltype", CELL_TYPES, ids=lambda cls: cls.label)
def test_nodes_are_in_the_order_of_vtk(celltype):
    # the master coordinates of the nodes, in the VTK order, are an affine image of
    # the parametric coordinates VTK gives to the nodes of the cell
    import vtk

    G = celltype.Geometry
    cell = vtk.vtkGenericCell()
    cell.SetCellType(G.vtk_cell_id)
    n = cell.GetNumberOfPoints()
    assert n == G.number_of_nodes
    pc = cell.GetParametricCoords()
    pc = np.array([pc[i] for i in range(3 * n)]).reshape(n, 3)
    pc = pc[:, : cell.GetCellDimension()]

    master = np.atleast_2d(G.master_coordinates().T).T
    order = vtk_node_order(G)
    master_vtk = master if order is None else master[order]

    A = np.hstack([pc, np.ones((n, 1))])
    X = np.linalg.lstsq(A, master_vtk, rcond=None)[0]
    assert np.allclose(A @ X, master_vtk)


def test_l3_would_not_match_without_reordering():
    # the check above would catch the bug of #189
    import vtk

    cell = vtk.vtkGenericCell()
    cell.SetCellType(L3.Geometry.vtk_cell_id)
    pc = cell.GetParametricCoords()
    pc = np.array([pc[3 * i] for i in range(3)])[:, None]
    A = np.hstack([pc, np.ones((3, 1))])
    master = L3.Geometry.master_coordinates()[:, None]
    X = np.linalg.lstsq(A, master, rcond=None)[0]
    assert not np.allclose(A @ X, master)


def test_reordering_round_trip():
    topology = np.array([[3, 4, 5], [5, 6, 7]])
    vtk_topology = topology_to_vtk(L3.Geometry, topology)
    assert vtk_topology.tolist() == [[3, 5, 4], [5, 7, 6]]
    assert np.array_equal(topology_from_vtk(L3.Geometry, vtk_topology), topology)
    # a cell type in the order of VTK is left as it is
    assert vtk_node_order(cells.L2.Geometry) is None
    assert np.array_equal(topology_to_vtk(cells.L2.Geometry, topology[:, :2]), topology[:, :2])


def test_invalid_node_order_raises():
    class Geometry(L3.Geometry):
        vtk_node_order = (0, 1, 1)

    with pytest.raises(ValueError):
        vtk_node_order(Geometry)


@pytest.mark.skipif(not __haspyvista__, reason="needs PyVista")
@pytest.mark.parametrize("celltype", CELL_TYPES, ids=lambda cls: cls.label)
def test_round_trip_through_pyvista_and_meshio(celltype):
    import meshio
    from meshio._vtk_common import vtk_to_meshio_type

    mesh = _master_cell(celltype)
    measure = mesh.celldata.measures()
    topology = mesh.celldata.topology().to_numpy()

    grid = _the_grid(mesh.to_pv())
    NDIM = celltype.Geometry.number_of_spatial_dimensions
    if NDIM < 3:
        # the cell size filter of older versions of VTK gets some quadratic solids
        # wrong (VTK 9.3: H27, W18) and the sign of wedges, so solids rely on the
        # parametric coordinates checked above
        key = {1: "Length", 2: "Area"}[NDIM]
        assert np.allclose(grid.compute_cell_sizes().cell_data[key], measure)
        sizes = mesh.celldata.to_pv().compute_cell_sizes()
        assert np.allclose(sizes.cell_data[key], measure)

    # what meshio reads from a VTK file
    as_meshio = meshio.Mesh(
        grid.points,
        [(vtk_to_meshio_type[int(k)], v) for k, v in grid.cells_dict.items()],
    )
    for back in (PolyData.from_pv(grid), PolyData.from_meshio(as_meshio)):
        (block,) = list(back.cellblocks(inclusive=True))
        assert np.array_equal(block.celldata.topology().to_numpy(), topology)
        assert np.allclose(block.celldata.measures(), measure)


@pytest.mark.skipif(not __haspyvista__, reason="needs PyVista")
def test_straight_l3_has_its_length_in_pyvista():
    # the example of #189
    frame = CartesianFrame(dim=3)
    x = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]])
    celldata = L3(topology=np.array([[0, 1, 2]]), frames=frame)
    mesh = PolyData(PointData(x=x, frame=frame), celldata)
    grid = _the_grid(mesh.to_pv())
    assert np.allclose(grid.compute_cell_sizes().cell_data["Length"], [2.0])
