"""
Section 2.7 of the data model proposal: nothing round-trips through a file.

The pickle test asserts the target behaviour, implemented by P1.5 (see also
``tests/polydata/test_copy_and_pickle.py``). The parquet test pins today's
behaviour, which P7 (persistence) replaces.
"""

import pickle

import numpy as np
import pytest

from sigmaepsilon.mesh import PolyData

pytestmark = pytest.mark.audit("2.7")


def test_pickle_keeps_point_and_cell_data(mixed_mesh: PolyData):
    loaded = pickle.loads(pickle.dumps(mixed_mesh))

    assert loaded.pointdata is not None
    assert np.allclose(loaded.pointdata.x, mixed_mesh.pointdata.x)
    assert loaded["Solids"].celldata is not None
    solids = mixed_mesh["Solids"].celldata
    assert np.all(loaded["Solids"].celldata.connectivity == solids.connectivity)


def test_parquet_export_has_no_reader(mixed_mesh: PolyData, tmp_path):
    mixed_mesh.to_parquet(
        str(tmp_path / "points.parquet"), str(tmp_path / "cells.parquet")
    )

    assert (tmp_path / "points.parquet").exists()
    assert (tmp_path / "cells.parquet").exists()
    assert not hasattr(PolyData, "from_parquet")
