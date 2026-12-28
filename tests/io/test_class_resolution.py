"""
The classes of a loaded mesh (section 3.12 of design/data-model-proposal.md, "Classes
on load"): the saved classes, entry points, the fallback along the labels of the
bases, and ``resolve="base"``.
"""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from sigmaepsilon.mesh import LineData, PointData, PolyData, TriMesh
from sigmaepsilon.mesh.cells import H8
from sigmaepsilon.mesh.data import registry
from sigmaepsilon.mesh.data.fields import FieldSpec
from sigmaepsilon.mesh.data.registry import ENTRY_POINT_GROUP, celltypes, label_chain

from .compare import assert_same_mesh
from .meshes import line_mesh, nested_mesh

__schema_version__ = 2


class SolidH8(H8):
    label = "Test_SolidH8"

    class Schema:
        C = FieldSpec(kind="array", location="cell", shape=(6, 6), dtype="float64")


class LabelledPoints(PointData):
    label = "Test_LabelledPoints"


def solid_mesh() -> PolyData:
    coords = np.random.rand(8, 3)
    cells = SolidH8(topology=np.arange(8).reshape(1, 8), C=np.eye(6)[None])
    return PolyData(PointData(x=coords), cells)


@pytest.fixture
def entry_points(monkeypatch):
    """Fake entry points of the group, read again by every test."""
    monkeypatch.setitem(registry._state, "entry_points_loaded", False)
    loaded = []

    def install(*modules):
        def fake_entry_points(group):
            assert group == ENTRY_POINT_GROUP
            return [
                SimpleNamespace(name=f"ep{i}", value=f"pkg{i}.classes", load=load)
                for i, load in enumerate(modules)
            ]

        monkeypatch.setattr(registry, "entry_points", fake_entry_points)
        return loaded

    return install


def test_the_saved_classes_come_back():
    loaded = PolyData.from_dict(nested_mesh().to_dict())
    assert type(loaded["Beams"]) is LineData
    assert type(loaded["Cap"]) is TriMesh
    assert type(PolyData.from_dict(line_mesh().to_dict())) is LineData
    assert type(LineData.from_dict(line_mesh().to_dict())) is LineData


def test_a_subclass_of_the_class_asked_for():
    loaded = PolyData.from_dict(solid_mesh().to_dict())
    assert type(loaded.celldata) is SolidH8
    assert np.array_equal(loaded.celldata.C, np.eye(6)[None])


def test_a_class_that_is_not_a_subclass_raises():
    with pytest.raises(TypeError, match="holds a PolyData, not a LineData"):
        LineData.from_dict(nested_mesh().to_dict())


def test_a_container_falls_back_along_its_bases(entry_points):
    entry_points()
    d = nested_mesh().to_dict()
    d["description"]["blocks"][4]["container"] = ["Test_FrameMesh", "LineData", "PolyData"]
    with pytest.warns(UserWarning, match="'Test_FrameMesh' isn't registered"):
        loaded = PolyData.from_dict(d)
    assert type(loaded["Beams"]) is LineData
    # the labels of the file are written back
    blocks = loaded.to_dict()["description"]["blocks"]
    assert blocks[4]["container"] == ["Test_FrameMesh", "LineData", "PolyData"]
    # unless the block is replaced by another class
    loaded["Beams"] = LineData(celldata=loaded["Beams"].celldata)
    blocks = loaded.to_dict()["description"]["blocks"]
    beams = next(b for b in blocks if b["path"] == ["Beams"])
    assert beams["container"] == ["LineData", "PolyData"]


def test_a_root_whose_fallback_is_not_a_subclass_raises(entry_points):
    entry_points()
    d = line_mesh().to_dict()
    d["description"]["blocks"][0]["container"] = ["Test_FemLine", "PolyData"]
    with pytest.warns(UserWarning, match="isn't registered"):
        with pytest.raises(TypeError, match="holds a PolyData, not a LineData"):
            LineData.from_dict(d)


def test_no_known_label_raises(entry_points):
    entry_points()
    d = line_mesh().to_dict()
    d["description"]["blocks"][0]["container"] = ["Test_X", "Test_Y"]
    with pytest.raises(TypeError, match="none of the labels"):
        PolyData.from_dict(d)


def test_an_empty_chain_of_labels():
    assert registry.containers.lookup([]) is None


def test_a_label_of_point_data_is_not_a_cell_type():
    assert "Test_LabelledPoints" in celltypes
    d = solid_mesh().to_dict()
    d["description"]["blocks"][0]["cell"]["celltype"] = ["Test_LabelledPoints"]
    with pytest.raises(TypeError, match="is not a cell type"):
        PolyData.from_dict(d)


def test_cells_fall_back_and_their_fields_are_kept_opaque(entry_points):
    entry_points()
    mesh = solid_mesh()
    d = mesh.to_dict()
    d["description"]["blocks"][0]["cell"]["celltype"][0] = "Test_MissingSolid"
    with pytest.warns(UserWarning) as record:
        loaded = PolyData.from_dict(d)
    messages = [str(w.message) for w in record]
    assert any("'Test_MissingSolid' isn't registered" in m for m in messages)
    assert any("doesn't declare the core fields ['C']" in m for m in messages)
    assert type(loaded.celldata) is SolidH8.__mro__[1]  # H8
    assert "C" not in loaded.celldata.core
    # written back unchanged
    again = loaded.to_dict()
    cell = again["description"]["blocks"][0]["cell"]
    assert cell["celltype"] == d["description"]["blocks"][0]["cell"]["celltype"]
    C = next(f for f in cell["core"] if f["name"] == "C")
    assert C["owner"]["version"] == 2
    assert np.array_equal(again["arrays"][C["array"]], np.eye(6)[None])
    assert again["description"]["schema_versions"][C["owner"]["package"]] == 2


def test_classes_of_entry_points_are_registered_on_demand(entry_points):
    made = {}

    def load():
        class EntryPointMesh(PolyData):
            label = "Test_EntryPointMesh"

        made["cls"] = EntryPointMesh

    def broken():
        raise ImportError("no such module")

    entry_points(broken, load)
    d = line_mesh().to_dict()
    d["description"]["blocks"][0]["container"] = ["Test_EntryPointMesh", "PolyData"]
    with pytest.warns(RuntimeWarning, match="'ep0'.*couldn't be loaded"):
        loaded = PolyData.from_dict(d)
    assert type(loaded) is made["cls"]
    assert label_chain(made["cls"]) == ["Test_EntryPointMesh", "PolyData"]


def test_entry_points_are_read_once_and_only_for_unknown_labels(monkeypatch):
    calls = []
    monkeypatch.setitem(registry._state, "entry_points_loaded", False)
    monkeypatch.setattr(registry, "entry_points", lambda group: calls.append(group) or [])
    PolyData.from_dict(nested_mesh().to_dict())
    assert calls == []
    d = line_mesh().to_dict()
    d["description"]["blocks"][0]["container"] = ["Test_Unknown", "LineData"]
    for _ in range(2):
        with pytest.warns(UserWarning):
            PolyData.from_dict(d)
    assert calls == [ENTRY_POINT_GROUP]


def test_resolve_base_uses_the_classes_of_this_package_only(monkeypatch):
    def fail(group):
        raise AssertionError("no entry point is read with resolve='base'")

    monkeypatch.setitem(registry._state, "entry_points_loaded", False)
    monkeypatch.setattr(registry, "entry_points", fail)
    d = solid_mesh().to_dict()
    d["description"]["blocks"][0]["container"] = ["Test_Unknown", "PolyData"]
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        loaded = PolyData.from_dict(d, resolve="base")
    messages = [str(w.message) for w in record]
    assert messages == [
        "The fields of 'tests.io.test_class_resolution' are kept as they are and saved "
        "again unchanged: resolve='base' loads the classes of sigmaepsilon.mesh only"
    ]
    assert "C" in loaded.celldata._opaque_
    assert type(loaded) is PolyData
    assert type(loaded.celldata) is H8
    # the labels are written back
    again = loaded.to_dict()["description"]["blocks"][0]
    assert again["container"] == ["Test_Unknown", "PolyData"]
    assert again["cell"]["celltype"][0] == "Test_SolidH8"


def test_resolve_base_round_trip_of_the_classes_of_this_package():
    mesh = nested_mesh()
    assert_same_mesh(mesh, PolyData.from_dict(mesh.to_dict(), resolve="base"))
