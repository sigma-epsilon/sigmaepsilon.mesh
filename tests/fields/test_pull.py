"""
Tests of `PointData.pull` and `CellData.pull` over the field store, for fields with
location "cell" and "node" (P3.8 of the data model plan).
"""

import numpy as np
import pytest

from sigmaepsilon.mesh import PolyData, PointData, grid
from sigmaepsilon.mesh.space import CartesianFrame
from sigmaepsilon.mesh.cells import H8, L2, Q4
from sigmaepsilon.mesh.utils import collect_nodal_data


def _mesh():
    """Two blocks of H8 cells and a block of L2 cells sharing one point cloud."""
    frame = CartesianFrame(dim=3)
    coords, topo = grid(size=(3, 1, 1), shape=(3, 1, 1), eshape="H8")
    mesh = PolyData(PointData(x=coords, frame=frame))
    mesh["left"] = PolyData(H8(topology=topo[:1], frames=frame))
    mesh["right"] = PolyData(H8(topology=topo[1:], frames=frame))
    edges = np.array([[topo[0, 0], topo[0, 1]], [topo[2, 1], topo[2, 2]]])
    mesh["beams"] = PolyData(L2(topology=edges, frames=frame))
    return mesh


def _blocks(mesh):
    return [b.celldata for b in mesh.cellblocks(inclusive=True)]


def _pull_3_6(mesh, key):
    """The computation of `PointData.pull` in 3.6, for fields on every block."""
    ndf = mesh.nodal_distribution_factors()
    res = np.zeros(len(mesh.pointdata))
    for cd in _blocks(mesh):
        values = np.asarray(cd[key], dtype=float)
        values = np.repeat(values, cd.connectivity.shape[1]).reshape(cd.connectivity.shape)
        collect_nodal_data(values, cd.connectivity, cd.id, ndf, res)
    return res


def test_a_cell_field_on_every_block_gives_the_values_of_3_6():
    mesh = _mesh()
    for i, cd in enumerate(_blocks(mesh)):
        cd["damage"] = np.arange(len(cd), dtype=float) + 10 * i
    expected = _pull_3_6(mesh, "damage")
    assert np.allclose(mesh.pointdata.pull("damage"), expected)

    ndf = mesh.nodal_distribution_factors(weights="uniform")
    assert mesh.pointdata.pull("damage", ndf=ndf).shape == expected.shape


def test_blocks_without_the_field_are_left_out():
    mesh = _mesh()
    mesh["left"].celldata["damage"] = np.array([1.0])
    mesh["right"].celldata["damage"] = np.array([1.0, 1.0])
    pulled = mesh.pointdata.pull("damage")
    # the points of the beams are points of hexahedra too, and get exactly 1
    used = np.unique(np.concatenate([cd.connectivity.ravel() for cd in _blocks(mesh)[:2]]))
    assert np.allclose(pulled[used], 1.0)


def test_points_without_cells_get_zeros():
    frame = CartesianFrame(dim=3)
    coords, topo = grid(size=(2, 1, 1), shape=(2, 1, 1), eshape="H8")
    coords = np.vstack([coords, [[5.0, 5.0, 5.0]]])
    mesh = PolyData(PointData(x=coords, frame=frame), H8(topology=topo, frames=frame))
    mesh.celldata["damage"] = np.array([2.0, 2.0])
    pulled = mesh.pointdata.pull("damage")
    assert pulled.shape == (len(coords),)
    assert np.allclose(pulled[:-1], 2.0) and pulled[-1] == 0.0


def test_no_block_with_the_field():
    with pytest.raises(KeyError, match="No cell block of the mesh has a field 'nope'"):
        _mesh().pointdata.pull("nope")


def test_node_fields_and_components():
    mesh = _mesh()
    for cd in _blocks(mesh):
        nE, nNE = cd.connectivity.shape
        nodal = np.ones((nE, nNE, 2)) * [1.0, -1.0]
        cd.data.set("stress", nodal, location="node")
        cd["velocity"] = np.ones((nE, 3)) * [1.0, 2.0, 3.0]
    stress = mesh.pointdata.pull("stress")
    assert stress.shape == (len(mesh.pointdata), 2)
    assert np.allclose(stress, [1.0, -1.0])
    # a cell field with components: one value per cell, at every node of it
    velocity = mesh.pointdata.pull("velocity")
    assert velocity.shape == (len(mesh.pointdata), 3)
    assert np.allclose(velocity, [1.0, 2.0, 3.0])


def test_node_values_are_averaged():
    frame = CartesianFrame(dim=3)
    coords, topo = grid(size=(2, 1), shape=(2, 1), eshape="Q4")
    mesh = PolyData(PointData(x=coords, frame=frame), Q4(topology=topo, frames=frame))
    values = np.array([[0.0, 0.0, 0.0, 0.0], [4.0, 4.0, 4.0, 4.0]])
    mesh.celldata.data.set("s", values, location="node")
    pulled = mesh.pointdata.pull("s")
    shared = np.intersect1d(topo[0], topo[1])
    assert np.allclose(pulled[shared], 2.0)


def test_a_cell_field_with_one_value_per_node_reads_as_in_3_6_with_a_warning():
    frame = CartesianFrame(dim=3)
    coords, topo = grid(size=(2, 1), shape=(2, 1), eshape="Q4")
    mesh = PolyData(PointData(x=coords, frame=frame), Q4(topology=topo, frames=frame))
    values = np.array([[0.0, 0.0, 0.0, 0.0], [4.0, 4.0, 4.0, 4.0]])
    mesh.celldata["s"] = values  # location "cell", shape (4,)
    with pytest.warns(FutureWarning, match='location="node"'):
        pulled = mesh.pointdata.pull("s")
    mesh.celldata.data.set("s_node", values, location="node")
    assert np.allclose(pulled, mesh.pointdata.pull("s_node"))


def test_master_fields_are_not_pulled():
    mesh = _mesh()
    cd = mesh["left"].celldata
    cd.data.set("state", np.zeros((1, 1, 2)), location="master", at=np.zeros((1, 3)))
    with pytest.raises(NotImplementedError, match='location="master"'):
        mesh.pointdata.pull("state")


def test_pulling_by_an_internal_name_warns():
    mesh = _mesh()
    with pytest.warns(DeprecationWarning, match="internal name '__x'"):
        x = mesh["left"].celldata.pull("__x")
    assert x.shape == (1, 8, 3)


def test_cell_data_pull():
    mesh = _mesh()
    cd = mesh["right"].celldata
    nP = len(mesh.pointdata)
    mesh.pointdata["T"] = np.arange(nP, dtype=float)
    mesh.pointdata["u"] = np.ones((nP, 3))
    mesh.pointdata["sigma"] = np.ones((nP, 3, 3))

    T = cd.pull("T")
    assert T.shape == (2, 8, 1)
    assert np.allclose(T[..., 0], cd.connectivity)
    assert cd.pull("u").shape == (2, 8, 3)
    assert cd.pull("sigma").shape == (2, 8, 3, 3)
    assert np.allclose(cd.pull("T", ndf=np.full((2, 8), 0.5))[..., 0], cd.connectivity / 2)

    ndf = mesh.nodal_distribution_factors()
    assert cd.pull("T", ndf=ndf).shape == (2, 8, 1)
    assert np.allclose(cd.pull(np.arange(nP, dtype=float)), T)
    assert np.allclose(cd.pull("x"), mesh.pointdata.x[cd.connectivity])

    with pytest.raises(KeyError, match="nope"):
        cd.pull("nope")
    with pytest.raises(TypeError, match="string or a NumPy array"):
        cd.pull(3)
