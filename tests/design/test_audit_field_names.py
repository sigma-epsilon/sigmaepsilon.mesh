"""
Section 2.1 of the data model proposal: internal and user field names can clash.

P3.4 keeps the core fields and the user fields apart, so they can't clash. P3.6
exports the fields under their plain names, and a user field with the name of a
core field under ``"data.<name>"``.
"""

import numpy as np
import pytest

from sigmaepsilon.mesh import PolyData
from sigmaepsilon.mesh.cells import T3

pytestmark = pytest.mark.audit("2.1")


def test_point_and_cell_data_have_no_prefixes(mixed_mesh: PolyData):
    assert mixed_mesh.pointdata.fields == ["x", "id"]
    assert mixed_mesh["Solids"].celldata.fields == ["connectivity", "frames", "id"]


def test_writing_an_internal_name_is_rejected(mixed_mesh: PolyData):
    db = mixed_mesh["Solids"].celldata
    assert np.all(db.id == [0, 1])

    with pytest.raises(ValueError, match="internal name of the core field 'id'"):
        db["_id"] = np.zeros(2, dtype=int)

    assert np.all(db.id == [0, 1])


def test_user_field_can_have_the_name_of_a_core_field(mixed_mesh: PolyData):
    db = mixed_mesh["Solids"].celldata
    topology = db.connectivity.copy()
    users_array = np.full((2, 8), 99)

    db["nodes"] = users_array
    db.data["id"] = np.array([100, 101])

    assert db.fields[-2:] == ["nodes", "data.id"]
    assert np.all(db["nodes"] == users_array)
    assert np.all(db.connectivity == topology)
    assert np.all(db.data["id"] == [100, 101]) and np.all(db.id == [0, 1])
    assert list(db.data) == ["nodes", "id"]


def test_fields_argument_maps_public_names_onto_core_fields():
    topology = np.array([[0, 1, 2], [1, 2, 3]])
    with pytest.warns(DeprecationWarning, match="it is removed in 4.0"):
        cd = T3(
            topology=topology,
            fields={"t": np.array([5.0, 6.0]), "id": np.array([7, 8])},
        )

    assert "t" not in cd.data and "id" not in cd.data
    assert np.all(cd.t == [5.0, 6.0])
    assert np.all(cd.id == [7, 8])


def test_exports_use_plain_names(mixed_mesh: PolyData, tmp_path):
    import awkward as ak

    pd = mixed_mesh.pointdata
    cd = mixed_mesh["Solids"].celldata

    assert set(pd.to_dataframe().columns.get_level_values(0)) == {"x", "id"}
    columns = set(cd.to_dataframe().columns.get_level_values(0))
    assert columns == {"connectivity", "frames", "id"}

    path = tmp_path / "cells.parquet"
    cd.to_parquet(str(path))
    assert ak.from_parquet(str(path)).fields == ["connectivity", "frames", "id"]
