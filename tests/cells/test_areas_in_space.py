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
