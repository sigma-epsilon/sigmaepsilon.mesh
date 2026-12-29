"""
P3.6 of ``design/data-model-implementation-plan.md``: the exports of point and cell
data have one column per field, under the plain names of the fields (section 2.1 of
the data model proposal, last bullet), and are built without Python lists (section
2.7).
"""

import awkward as ak
import numpy as np
import pytest

from sigmaepsilon.mesh import CartesianFrame, PointData, PolyData
from sigmaepsilon.mesh.cells import H8, L2, Q4
from sigmaepsilon.mesh.grid import grid


@pytest.fixture
def cells() -> H8:
    _, topology = grid(size=(2, 1, 1), shape=(2, 1, 1), eshape="H8")
    cells = H8(topology=topology, frames=CartesianFrame(dim=3), activity=True)
    cells.data["load"] = np.array([1.0, 2.0])
    return cells


def test_names_of_the_exports(cells: H8):
    assert cells.fields == ["connectivity", "frames", "activity", "load"]
    assert list(cells.to_dict()) == cells.fields
    assert cells.to_ak().fields == cells.fields


def test_a_user_field_with_the_name_of_a_core_field(cells: H8, tmp_path):
    cells.data["activity"] = np.array([0.5, 0.5])
    cells.data["frames"] = np.array([1, 2])
    cells.data["data.x"] = np.array([3, 4])

    names = ["data.activity", "data.frames", "data.data.x"]
    assert cells.fields[-3:] == names
    exported = cells.to_dict()
    assert np.array_equal(exported["activity"], [True, True])
    assert np.array_equal(exported["data.activity"], [0.5, 0.5])

    path = str(tmp_path / "cells.parquet")
    cells.to_parquet(path)
    copy = H8.from_parquet(path)
    assert copy.fields == cells.fields
    assert np.array_equal(copy.data["data.x"], [3, 4])
    assert np.array_equal(copy.activity, [True, True])


def test_columns_are_regular_arrays(cells: H8):
    record = cells.to_ak()

    assert str(record.type) == (
        "2 * {connectivity: 8 * int64, frames: 3 * 3 * float64, activity: bool, "
        "load: float64}"
    )
    # a uniform value is exported for every item
    assert np.array_equal(cells.to_dict()["activity"], [True, True])
    assert cells.to_akarray().fields == record.fields


def test_dataframe_and_list(cells: H8):
    frame = cells.to_dataframe(fields=["load"])

    assert list(frame.columns) == ["load"]
    assert cells.to_list(fields=["load"]) == [{"load": 1.0}, {"load": 2.0}]


def test_parquet_round_trip(cells: H8, tmp_path):
    path = str(tmp_path / "cells.parquet")
    cells.to_parquet(path)

    read = H8.from_parquet(path)

    assert read.fields == cells.fields
    assert np.array_equal(read.connectivity, cells.connectivity)
    assert np.array_equal(read.frames, cells.frames)
    assert np.array_equal(read.data["load"], cells.data["load"])


def test_parquet_files_of_version_3_6_raise(tmp_path):
    path = str(tmp_path / "points.parquet")
    x = np.arange(6, dtype=float).reshape(2, 3)
    columns = {"__x": x, "__activity": np.array([True, False]), "T": np.ones(2)}
    ak.to_parquet(ak.zip(columns, depth_limit=1), path)

    with pytest.raises(ValueError, match="no column 'x'.*version 3.8"):
        PointData.from_parquet(path)


def test_internal_names_of_3_6_are_unknown(cells: H8):
    with pytest.raises(KeyError):
        cells.to_dict(fields=["_topology"])
    with pytest.raises(KeyError):
        cells.to_numpy("_topology")


def test_the_mesh_concatenates_the_columns_of_the_blocks():
    frame = CartesianFrame(dim=3)
    coords, topology = grid(size=(2, 1, 1), shape=(2, 1, 1), eshape="H8")
    mesh = PolyData(PointData(x=coords, frame=frame))
    mesh["solids"] = PolyData(H8(topology=topology, frames=frame))
    mesh["beams"] = PolyData(L2(topology=topology[:, :2], frames=frame, A=2.0))

    points, cells = mesh.to_ak()

    assert len(points) == len(coords) and points.fields == ["x", "id"]
    assert len(cells) == 4
    assert cells.fields == ["connectivity", "frames", "id", "A"]
    assert "A: ?float64" in str(cells.type)
    assert ak.to_list(cells["A"]) == [None, None, 2.0, 2.0]


def test_merged_blocks_keep_their_user_fields():
    frame = CartesianFrame(dim=3)
    coords, topology = grid(size=(2, 1), shape=(2, 1), eshape="Q4")
    mesh = PolyData()
    mesh["a"] = PolyData(PointData(x=coords, frame=frame))
    mesh["a"].pointdata.data["x"] = np.ones(len(coords))
    mesh["a"]["cells"] = PolyData(Q4(topology=topology, frames=frame))

    mesh.to_standard_form()

    assert np.array_equal(mesh.pointdata.data["x"], np.ones(len(coords)))
    assert np.array_equal(mesh.pointdata.x, coords)
