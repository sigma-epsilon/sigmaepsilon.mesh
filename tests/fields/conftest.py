import numpy as np
import pytest

from sigmaepsilon.mesh.data.fields import FieldHost

N_POINTS = 27
N_CELLS = 8  # a 2 x 2 x 2 grid of H8 cells


@pytest.fixture
def points() -> FieldHost:
    return FieldHost(n_items=N_POINTS, cell_data=False)


@pytest.fixture
def cells() -> FieldHost:
    """Cell data of H8 cells: 8 nodes per cell, 3 master coordinates."""
    return FieldHost(n_items=N_CELLS, cell_data=True, nodes_per_cell=8, master_dim=3)


@pytest.fixture
def gauss8() -> np.ndarray:
    g = 1 / np.sqrt(3)
    return (
        np.array(np.meshgrid([-g, g], [-g, g], [-g, g], indexing="ij")).reshape(3, -1).T
    )
