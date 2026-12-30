"""
The areas of 2d cells are measured in the frames of the cells, so a cell that is not
parallel to the x-y plane has its true area.
"""

import numpy as np
import pytest

from sigmaepsilon.mesh import PointData, PolyData
from sigmaepsilon.mesh.cells import Q4, Q8, Q9, T3, T6
from sigmaepsilon.mesh.utils.space import frames_of_surfaces

# the corners of the unit square in the x-z plane, then the midside nodes and the center
SQUARE = np.array(
    [
        [0.0, 0, 0],
        [1, 0, 0],
        [1, 0, 1],
        [0, 0, 1],
        [0.5, 0, 0],
        [1, 0, 0.5],
        [0.5, 0, 1],
        [0, 0, 0.5],
        [0.5, 0, 0.5],
    ]
)


@pytest.mark.parametrize(
    "celltype, topology, area",
    [
        (Q4, [[0, 1, 2, 3]], 1.0),
        (Q4, [[0, 3, 2, 1]], 1.0),  # the other way around
        (Q8, [[0, 1, 2, 3, 4, 5, 6, 7]], 1.0),
        (Q9, [[0, 1, 2, 3, 4, 5, 6, 7, 8]], 1.0),
        (T3, [[0, 1, 2]], 0.5),
        (T6, [[0, 1, 2, 4, 5, 8]], 0.5),
    ],
)
def test_area_of_a_cell_in_the_xz_plane(celltype, topology, area):
    topology = np.array(topology)
    frames = frames_of_surfaces(SQUARE, topology[:, :3])
    mesh = PolyData(
        PointData(x=SQUARE), celltype(topology=topology, frames=frames, t=1.0)
    )
    assert np.allclose(mesh.celldata.areas(), [area])
    assert np.isclose(mesh.area(), area)


def test_the_default_frames_fit_the_cells():
    # the example of issue #196: no frames given, the cells get frames fitted to them
    coords = SQUARE[:4]
    mesh = PolyData(PointData(x=coords), Q4(topology=np.array([[0, 1, 2, 3]]), t=1.0))
    assert np.allclose(mesh.celldata.areas(), [1.0])


def test_a_tilted_cell():
    coords = SQUARE[:4].copy()
    coords[:, 1] = 0.5 * coords[:, 2]
    mesh = PolyData(PointData(x=coords), Q4(topology=np.array([[0, 1, 2, 3]]), t=1.0))
    assert np.allclose(mesh.celldata.areas(), [np.sqrt(1.25)])


def test_pull_weights_of_cells_out_of_the_xy_plane():
    # two cells perpendicular to the x-y plane, sharing an edge
    coords = np.array(
        [[0.0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1], [2, 0, 0], [2, 0, 1]]
    )
    topology = np.array([[0, 1, 2, 3], [1, 4, 5, 2]])
    mesh = PolyData(PointData(x=coords), Q4(topology=topology, t=1.0))
    mesh.celldata["values"] = np.array([0.0, 100.0])
    pulled = mesh.pointdata.pull("values")
    assert np.allclose(pulled, [0, 50, 50, 0, 100, 100])
