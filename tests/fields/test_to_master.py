"""
Tests of `CellData.to_master`, mapping points to the cells that contain them and to
their master coordinates (P3.7 of the data model plan).
"""

import numpy as np
import pytest

from sigmaepsilon.mesh import PolyData, PointData, grid
from sigmaepsilon.mesh.space import CartesianFrame, PointCloud
from sigmaepsilon.mesh.cells import (
    L2,
    L3,
    T3,
    T6,
    Q4,
    Q8,
    Q9,
    TET4,
    TET10,
    H8,
    H27,
    W6,
    W18,
)
from sigmaepsilon.mesh.utils.master import inside_master, master_domain

CELLS = [L2, L3, T3, T6, Q4, Q8, Q9, TET4, TET10, H8, H27, W6, W18]
ROT = np.array(
    [[0.36, 0.48, -0.8], [-0.8, 0.6, 0.0], [0.48, 0.64, 0.6]]
)  # a rotation matrix


def _distort(xi, curved):
    """Maps master coordinates into 3d, nonlinearly if `curved`."""
    xi = np.atleast_2d(np.asarray(xi, dtype=float).T).T
    X = np.zeros((len(xi), 3))
    X[:, : xi.shape[1]] = 2.0 * xi + 1.0
    if curved:
        X[:, 0] += 0.1 * X[:, 1] ** 2
        X[:, 1] += 0.1 * X[:, 0] * (X[:, 2] if xi.shape[1] == 3 else 1.0)
        if xi.shape[1] < 3:
            X[:, 2] += 0.05 * X[:, 0] ** 2
    return X @ ROT.T


def _block(cell, curved=True, frame=None):
    frame = CartesianFrame(dim=3) if frame is None else frame
    lcoords = cell.Geometry.master_coordinates()
    curved = curved and cell.Geometry.number_of_nodes > 2**cell.Geometry.number_of_spatial_dimensions
    coords = _distort(lcoords, curved)
    topo = np.arange(len(coords))[None, :]
    mesh = PolyData(PointData(x=coords, frame=frame), cell(topology=topo, frames=frame))
    return mesh.celldata


def _random_master_points(cell, n, rng):
    G = cell.Geometry
    lcoords = G.master_coordinates()
    A, b = master_domain(lcoords)
    lo = np.atleast_2d(lcoords.T).T.min(axis=0)
    hi = np.atleast_2d(lcoords.T).T.max(axis=0)
    pts = rng.uniform(lo, hi, size=(20 * n, len(lo)))
    pts = pts[inside_master(pts, A, b, -1e-3)]
    return pts[:n]


@pytest.mark.parametrize("cell", CELLS, ids=lambda c: c.__name__)
def test_points_of_a_cell_map_back_to_their_master_coordinates(cell):
    rng = np.random.default_rng(0)
    cd = _block(cell)
    xi = _random_master_points(cell, 20, rng)
    x = cd.loc_to_glob(xi[:, 0] if xi.shape[1] == 1 else xi)[0]
    cells, xm = cd.to_master(x)
    assert cells.tolist() == [0] * len(xi)
    assert xm.shape == xi.shape
    assert np.allclose(xm, xi, atol=1e-9)


@pytest.mark.parametrize("cell", CELLS, ids=lambda c: c.__name__)
def test_the_nodes_map_to_the_master_coordinates_of_the_nodes(cell):
    cd = _block(cell)
    lcoords = np.atleast_2d(cell.Geometry.master_coordinates().T).T
    cells, xm = cd.to_master(cd.source_coords())
    assert cells.tolist() == [0] * len(lcoords)
    assert np.allclose(xm, lcoords, atol=1e-9)


@pytest.mark.parametrize("cell", CELLS, ids=lambda c: c.__name__)
def test_points_outside_get_no_cell(cell):
    cd = _block(cell)
    center = np.atleast_1d(cell.Geometry.master_center())
    inside = cd.loc_to_glob(center[0] if len(center) == 1 else center)[0]
    far = inside + 10.0
    off = inside + 1e-3 * ROT[2] if cell.Geometry.number_of_spatial_dimensions < 3 else far
    cells, xm = cd.to_master(np.vstack([far, off]))
    assert cells.tolist() == [-1, -1]
    assert np.all(np.isnan(xm))


def test_a_grid_of_cells_and_the_smallest_index_on_a_shared_face():
    frame = CartesianFrame(dim=3)
    coords, topo = grid(size=(3, 2, 1), shape=(3, 2, 1), eshape="H8")
    cd = PolyData(PointData(x=coords, frame=frame), H8(topology=topo, frames=frame)).celldata
    centers = cd.centers()
    cells, xm = cd.to_master(centers)
    assert cells.tolist() == list(range(len(topo)))
    assert np.allclose(xm, 0.0)

    # the point (1, 1, 0.5) is on an edge shared by four cells
    x = np.array([1.0, 1.0, 0.5])
    lo, hi = coords[topo].min(axis=1), coords[topo].max(axis=1)
    owners = np.nonzero(np.all((lo <= x) & (x <= hi), axis=1))[0]
    assert len(owners) == 4
    cells, xm = cd.to_master(x)
    assert cells.tolist() == [owners.min()]
    assert np.allclose(np.abs(xm[0, :2]), 1.0)


def test_points_given_in_another_frame():
    frame = CartesianFrame(dim=3)
    coords, topo = grid(size=(1, 1, 1), shape=(1, 1, 1), eshape="H8")
    cd = PolyData(PointData(x=coords, frame=frame), H8(topology=topo, frames=frame)).celldata
    moved = frame.fork("Space", [0, 0, np.pi / 2], "XYZ").move([0.5, 0.0, 0.0])
    x = np.array([[0.75, 0.25, 0.5]])
    x_moved = PointCloud(x, frame=frame).show(moved)
    assert not np.allclose(x_moved, x)
    cells, xm = cd.to_master(x_moved, frame=moved)
    assert cells.tolist() == [0]
    assert np.allclose(xm, [[0.5, -0.5, 0.0]])


def test_one_point_and_wrong_shapes():
    cd = _block(H8, curved=False)
    cells, xm = cd.to_master(cd.source_coords()[0])
    assert cells.shape == (1,) and xm.shape == (1, 3)
    with pytest.raises(ValueError, match="need 3 coordinates"):
        cd.to_master(np.zeros((2, 2)))
    cells, xm = cd.to_master(np.zeros((0, 3)))
    assert cells.shape == (0,) and xm.shape == (0, 3)


@pytest.mark.parametrize(
    "cell, points, inside",
    [
        (T3, [[-1 / 3, -1 / 3], [0.0, 1 / 3], [0.2, 0.2], [-0.4, 0.0]], [1, 1, 0, 0]),
        (Q9, [[1.0, -1.0], [0.0, 0.0], [1.01, 0.0]], [1, 1, 0]),
        (TET10, [[0.0, 0.0, 0.0], [-1 / 3, -1 / 3, 2 / 3], [0.1, 0.0, 0.0]], [1, 1, 0]),
        (W18, [[0.0, 1 / 3, 1.0], [0.2, 0.2, 0.0], [0.0, 0.0, -1.01]], [1, 0, 0]),
        (L3, [[-1.0], [0.5], [1.01]], [1, 1, 0]),
    ],
)
def test_master_domains_are_the_ones_in_the_docstrings(cell, points, inside):
    A, b = master_domain(cell.Geometry.master_coordinates())
    assert inside_master(np.array(points), A, b, 1e-12).astype(int).tolist() == inside
