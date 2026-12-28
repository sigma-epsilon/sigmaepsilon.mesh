"""
The one-way exports to VTK and PyVista: one grid of a subtree, built on the global
point ids, the cell types and the fields every block has.
"""

import numpy as np
import pytest

from sigmaepsilon.mesh import PolyData
from sigmaepsilon.mesh.utils.topology.nodeorder import topology_to_vtk

from .meshes import nested_mesh

pv = pytest.importorskip("pyvista")
vtk = pytest.importorskip("vtk")


def expected_cells(mesh: PolyData) -> list[np.ndarray]:
    """The coordinates of the nodes of every cell, in the node order of VTK."""
    frame = mesh.root.frame
    result = []
    for block in mesh.cellblocks(inclusive=True):
        source = block.source()
        x = source.pointdata.pointcloud().show(frame)
        topology = topology_to_vtk(block.celltype.Geometry, block.celldata.connectivity)
        result.extend(x[topology])
    return result


def test_one_grid_of_the_subtree():
    mesh = nested_mesh()
    grid = mesh.to_pv()
    assert isinstance(grid, pv.UnstructuredGrid)
    blocks = list(mesh.cellblocks(inclusive=True))
    assert grid.n_cells == sum(len(b.celldata) for b in blocks)
    types = np.concatenate(
        [np.full(len(b.celldata), b.celltype.Geometry.vtk_cell_id) for b in blocks]
    )
    assert np.array_equal(grid.celltypes, types)
    # the cells over two point clouds, in tree order
    for i, nodes in enumerate(expected_cells(mesh)):
        assert np.allclose(grid.get_cell(i).points, nodes)
    # only the points the cells use
    used = np.concatenate(
        [np.asarray(b.source().pointdata.id)[b.celldata.connectivity].ravel() for b in blocks]
    )
    assert grid.n_points == len(np.unique(used))
    # a block that uses some of the points
    assert mesh["Beams"].to_pv().n_points == len(
        np.unique(mesh["Beams"].celldata.connectivity)
    ) < len(mesh.coords())


def test_a_subtree_uses_the_points_of_the_root():
    mesh = nested_mesh()
    grid = mesh["Solids"].to_vtk()
    assert isinstance(grid, vtk.vtkUnstructuredGrid)
    assert grid.GetNumberOfCells() == len(mesh["Solids", "Part1"].celldata)
    wrapped = pv.wrap(grid)
    for i, nodes in enumerate(expected_cells(mesh["Solids"])):
        assert np.allclose(wrapped.get_cell(i).points, nodes)


def test_the_fields_every_block_has():
    mesh = nested_mesh()
    for block in mesh.cellblocks(inclusive=True):
        cells = block.celldata
        cells.data["load"] = np.arange(len(cells), dtype=float)
        cells.data["flag"] = np.ones(len(cells), dtype=bool)
        cells.data["vector"] = np.ones((len(cells), 3))
        cells.data["tensor"] = np.ones((len(cells), 2, 2))
    mesh["Plates"].celldata.data["only_here"] = np.zeros(len(mesh["Plates"].celldata))
    grid = mesh.to_pv()
    assert sorted(grid.cell_data) == ["flag", "load", "tensor", "vector"]
    assert grid.cell_data["vector"].shape == (grid.n_cells, 3)
    assert grid.cell_data["tensor"].shape == (grid.n_cells, 4)
    assert grid.cell_data["flag"].dtype == np.uint8
    expected = np.concatenate(
        [np.arange(len(b.celldata)) for b in mesh.cellblocks(inclusive=True)]
    )
    assert np.allclose(grid.cell_data["load"], expected)
    # the fields of a node or a sample point of the cells don't fit VTK
    assert "nodal" not in grid.cell_data and "gauss" not in grid.cell_data
    # the points of the cap have no temperature
    assert "temperature" not in grid.point_data
    mesh["Cap"].pointdata.data["temperature"] = np.zeros(3)
    grid = mesh.to_pv()
    x = mesh.coords()
    temperature = np.concatenate(
        [np.linspace(0, 1, len(mesh.pointdata)), np.zeros(3)]
    )
    for i in range(grid.n_points):
        j = np.flatnonzero(np.all(np.isclose(x, grid.points[i]), axis=1))
        assert np.isclose(grid.point_data["temperature"][i], temperature[j[0]])


def test_multiblock():
    mesh = nested_mesh()
    result = mesh.to_pv(multiblock=True)
    assert isinstance(result, pv.MultiBlock)
    assert result.keys() == ["Solids/Part1", "Plates", "Beams", "Cap"]
    assert result["Beams"].n_cells == len(mesh["Beams"].celldata)
    assert mesh["Cap"].to_vtk(multiblock=True).GetMetaData(0).Get(
        vtk.vtkCompositeDataSet.NAME()
    ) == "root"


class TestScalars:
    def test_a_field_not_every_block_has(self):
        with pytest.raises(KeyError, match="'damage' is no field that every block"):
            nested_mesh().to_pv(scalars="damage")

    def test_names_of_fields(self):
        mesh = nested_mesh()
        mesh["Cap"].pointdata.data["temperature"] = np.zeros(3)
        grid = mesh.to_pv(scalars="temperature")
        assert grid.point_data.active_scalars_name == "temperature"
        for block in mesh.cellblocks(inclusive=True):
            block.celldata.data["load"] = np.ones(len(block.celldata))
        grid = mesh.to_pv(scalars="load")
        assert grid.cell_data.active_scalars_name == "load"

    def test_values_of_the_points_or_the_cells(self):
        mesh = nested_mesh()
        x = mesh.coords()
        grid = mesh.to_pv(scalars=x[:, 2])
        assert np.allclose(grid.point_data["scalars"], grid.points[:, 2])
        grid = mesh.to_pv(scalars=np.arange(grid.n_cells, dtype=float))
        assert np.allclose(grid.cell_data["scalars"], np.arange(grid.n_cells))

    def test_errors(self):
        mesh = nested_mesh()
        with pytest.raises(ValueError, match="a value for each of the"):
            mesh.to_pv(scalars=np.zeros(2))
        with pytest.raises(TypeError, match="multiblock"):
            mesh.to_pv(multiblock=True, scalars="x")


def test_a_subtree_without_cells_raises():
    mesh = PolyData()
    mesh["A"] = PolyData()
    with pytest.raises(ValueError, match="no cells"):
        mesh.to_vtk()
