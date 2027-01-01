import weakref

import numpy as np
import pytest

from sigmaepsilon.mesh.config import __hasvtk__
from sigmaepsilon.mesh.vtkutils import mesh_to_vtkdata


pytestmark = pytest.mark.skipif(not __hasvtk__, reason="needs VTK")


@pytest.mark.filterwarnings("error:Call to deprecated method Set(NumberOfCells|Cells)")
@pytest.mark.parametrize("deepcopy", [False, True])
@pytest.mark.parametrize(
    "topology, offsets",
    [
        (np.array([[0, 1, 2], [2, 1, 3]], dtype=np.int64), [0, 3, 6]),
        (np.arange(12, dtype=np.int32).reshape(2, 6)[:, ::2], [0, 3, 6]),
        (np.empty((0, 3), dtype=np.int64), [0]),
        (np.empty((2, 0), dtype=np.int64), [0, 0, 0]),
    ],
)
def test_mesh_to_vtkdata(topology, offsets, deepcopy):
    from vtk.util.numpy_support import vtk_to_numpy

    _, cells = mesh_to_vtkdata(np.zeros((12, 3)), topology, deepcopy)
    assert cells.GetNumberOfCells() == len(topology)
    assert np.array_equal(vtk_to_numpy(cells.GetOffsetsArray()), offsets)
    assert np.array_equal(vtk_to_numpy(cells.GetConnectivityArray()), topology.ravel())


def test_shallow_cells_keep_the_numpy_buffer_alive():
    import vtk
    from vtk.util.numpy_support import get_numpy_array_type, vtk_to_numpy

    topology = np.array([[2, 0, 1]], dtype=get_numpy_array_type(vtk.VTK_ID_TYPE))
    owner = weakref.ref(topology)
    _, cells = mesh_to_vtkdata(np.zeros((3, 3)), topology, deepcopy=False)
    del topology

    assert owner() is not None
    assert np.array_equal(vtk_to_numpy(cells.GetConnectivityArray()), [2, 0, 1])
