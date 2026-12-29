"""
The format-neutral description of a mesh, `PolyData.to_dict` and
`PolyData.from_dict`.
"""

import json

import numpy as np
import pytest

from sigmaepsilon.mesh import CartesianFrame, PointData, PolyData
from sigmaepsilon.mesh.cells import H8, L2
from sigmaepsilon.mesh.data.fields import FieldSpec
from sigmaepsilon.mesh.io.description import FORMAT, FORMAT_VERSION, check_format

from .compare import assert_same_mesh
from .meshes import EXAMPLES, nested_mesh

__schema_version__ = 1


class CachedH8(H8):
    label = "Test_CachedH8"

    class Schema:
        stiffness = FieldSpec(kind="array", location="cell", persist=False)
        density = FieldSpec(kind="scalar", location="cell", dtype="float64")


@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_round_trip(name):
    mesh = EXAMPLES[name]()
    d = mesh.to_dict()
    json.dumps(d["description"])  # JSON values only
    assert_same_mesh(mesh, PolyData.from_dict(d))


def test_the_description_holds_the_format_and_the_versions():
    description = nested_mesh().to_dict()["description"]
    assert description["format"] == FORMAT
    assert description["format_version"] == FORMAT_VERSION
    assert description["schema_versions"] == {"sigmaepsilon.mesh": 1}
    assert "sigmaepsilon.mesh" in description["packages"]
    schema = description["schemas"]["sigmaepsilon.mesh.cells.h8.H8"]
    assert schema["connectivity"]["owner"]["package"] == "sigmaepsilon.mesh"


def test_the_labels_of_the_classes_and_their_bases_are_saved():
    blocks = nested_mesh().to_dict()["description"]["blocks"]
    by_path = {tuple(b["path"]): b for b in blocks}
    assert by_path[("Beams",)]["container"] == ["LineData", "PolyData"]
    assert by_path[("Beams",)]["cell"]["celltype"][0] == "L2"
    assert by_path[("Beams",)]["cell"]["frames"]["form"] == "indexed"
    assert by_path[("Solids", "Part1")]["cell"]["frames"]["form"] == "shared"
    assert by_path[("Plates",)]["cell"]["frames"]["form"] == "per_cell"


def test_only_the_values_set_are_saved():
    mesh = nested_mesh()
    blocks = mesh.to_dict()["description"]["blocks"]
    assert blocks[0]["config"] == mesh.config.local_values()
    assert blocks[0]["config"]["attrs"] == {"material": "steel"}
    loaded = PolyData.from_dict(mesh.to_dict())
    assert loaded.config.attrs.is_set("material")
    assert not loaded.config.attrs.is_set("t")


def test_the_cells_refer_to_the_points_of_their_source():
    loaded = PolyData.from_dict(nested_mesh().to_dict())
    assert loaded["Solids", "Part1"].celldata.pointdata is loaded.pointdata
    assert loaded["Cap"].celldata.pointdata is loaded["Cap"].pointdata
    assert np.array_equal(
        loaded["Cap"].celldata.id, nested_mesh()["Cap"].celldata.id
    )


def test_uniform_fields_stay_uniform():
    loaded = PolyData.from_dict(nested_mesh().to_dict())
    assert loaded.pointdata.data.is_uniform("velocity")
    assert loaded["Beams"].celldata.data.is_uniform("force")
    assert not loaded.pointdata.data.is_uniform("temperature")


def test_fields_that_dont_persist_are_not_saved():
    frame = CartesianFrame(dim=3)
    coords = np.random.rand(8, 3)
    topology = np.arange(8).reshape(1, 8)
    cells = CachedH8(
        topology=topology, frames=frame, stiffness=np.ones((1, 24, 24)), density=7.8
    )
    mesh = PolyData(PointData(x=coords, frame=frame), cells)
    d = mesh.to_dict()
    names = [f["name"] for f in d["description"]["blocks"][0]["cell"]["core"]]
    assert "stiffness" not in names and "density" in names
    assert not any("stiffness" in key for key in d["arrays"])
    loaded = PolyData.from_dict(d)
    assert type(loaded.celldata) is CachedH8
    assert loaded.celldata.stiffness is None
    assert np.allclose(loaded.celldata.density, 7.8)


def test_ids_stored_before_4_0_are_not_saved():
    mesh = nested_mesh()
    # ids of an earlier version, stored with the fields
    cells = mesh["Plates"].celldata
    cells._store._computed = frozenset()
    cells.core.set("id", np.arange(100, 100 + len(cells)))
    loaded = PolyData.from_dict(mesh.to_dict())
    assert np.array_equal(loaded["Plates"].celldata.id, nested_mesh()["Plates"].celldata.id)


def test_a_subtree_with_its_own_points():
    mesh = nested_mesh()
    loaded = PolyData.from_dict(mesh["Cap"].to_dict())
    assert_same_mesh(mesh["Cap"], loaded)
    assert loaded.is_root()


def test_a_subtree_without_its_points_raises():
    with pytest.raises(ValueError, match="outside of the block"):
        nested_mesh()["Solids"].to_dict()


def test_the_name_of_the_root_is_saved():
    mesh = nested_mesh()
    mesh._name = "model"
    assert PolyData.from_dict(mesh.to_dict())._name == "model"


def test_keys_that_are_not_strings_or_integers_raise():
    mesh = PolyData()
    mesh[1.5] = PolyData()
    with pytest.raises(TypeError, match="strings or integers"):
        mesh.to_dict()
    mesh = PolyData()
    mesh[3] = PolyData()
    assert list(PolyData.from_dict(mesh.to_dict())) == [3]


def test_configuration_values_that_are_not_json_values_raise():
    mesh = PolyData()
    mesh.config.style.backend_options["pyvista"] = {"scalars": np.zeros(3)}
    with pytest.raises(TypeError, match="JSON values"):
        mesh.to_dict()


def test_ragged_fields_raise():
    import awkward as ak

    mesh = PolyData(PointData(x=np.zeros((2, 3))))
    with pytest.raises((TypeError, ValueError)):
        mesh.pointdata["r"] = ak.Array([[1.0], [1.0, 2.0]])
    assert "r" not in mesh.to_dict()["description"]["blocks"][0]["point"]["data"]


def test_a_cell_type_without_a_label_raises():
    class Unlabelled(L2.__mro__[2]):  # CellData1d, which has no label
        pass

    mesh = PolyData(
        PointData(x=np.eye(3)), Unlabelled(topology=np.array([[0, 1]]))
    )
    with pytest.raises(TypeError, match="has no label"):
        mesh.to_dict()


class TestTheDescriptionIsChecked:
    def test_format_marker(self):
        with pytest.raises(ValueError, match="not a sigmaepsilon.mesh file"):
            check_format({"format_version": 1})
        with pytest.raises(ValueError, match="not a sigmaepsilon.mesh file"):
            check_format([])

    def test_newer_format(self):
        with pytest.raises(ValueError, match="newer"):
            check_format({"format": FORMAT, "format_version": FORMAT_VERSION + 1})

    def test_resolve(self):
        with pytest.raises(ValueError, match="resolve"):
            PolyData.from_dict(PolyData().to_dict(), resolve="nearest")

    def test_missing_root(self):
        d = nested_mesh().to_dict()
        d["description"]["blocks"] = d["description"]["blocks"][1:]
        with pytest.raises(ValueError, match="no root"):
            PolyData.from_dict(d)

    def test_missing_array(self):
        d = nested_mesh().to_dict()
        d["arrays"].pop("blocks/0/point/core/x")
        with pytest.raises(ValueError, match="missing"):
            PolyData.from_dict(d)

    def test_wrong_number_of_items(self):
        d = nested_mesh().to_dict()
        d["description"]["blocks"][0]["point"]["n"] += 1
        with pytest.raises(ValueError, match="the description says"):
            PolyData.from_dict(d)

    def test_a_value_that_doesnt_fit(self):
        d = nested_mesh().to_dict()
        d["arrays"]["blocks/0/point/data/temperature"] = np.zeros(2)
        with pytest.raises(ValueError, match="'temperature'"):
            PolyData.from_dict(d)
        d = nested_mesh().to_dict()
        d["arrays"]["blocks/3/cell/core/t"] = np.zeros(2)
        with pytest.raises(ValueError, match="'t'"):
            PolyData.from_dict(d)

    def test_frames_in_another_form(self):
        d = nested_mesh().to_dict()
        d["description"]["blocks"][2]["cell"]["frames"]["form"] = "per_cell"
        with pytest.raises(ValueError, match="stored as 'shared'"):
            PolyData.from_dict(d)

    def test_unknown_frame_class(self):
        d = nested_mesh().to_dict()
        d["description"]["blocks"][0]["point"]["frame"]["class"] = ["x.Frame"]
        with pytest.raises(TypeError, match="frame classes"):
            PolyData.from_dict(d)


class WithDefault(H8):
    label = "Test_WithDefault"

    class Schema:
        damping = FieldSpec(kind="scalar", location="cell", dtype="float64", default=0.05)


def test_defaults_of_fields_the_file_doesnt_have():
    frame = CartesianFrame(dim=3)
    mesh = PolyData(
        PointData(x=np.random.rand(8, 3), frame=frame),
        WithDefault(topology=np.arange(8).reshape(1, 8), frames=frame),
    )
    d = mesh.to_dict()
    cell = d["description"]["blocks"][0]["cell"]
    cell["core"] = [f for f in cell["core"] if f["name"] != "damping"]
    assert np.allclose(PolyData.from_dict(d).celldata.damping, 0.05)


def test_frames_with_an_origin_and_points_without_a_frame():
    frame = CartesianFrame(dim=3, origo=[1.0, 2.0, 3.0])
    mesh = PolyData(PointData(x=np.random.rand(8, 3), frame=frame))
    mesh["free"] = PolyData(PointData(x=np.random.rand(2, 3)))
    mesh["free"].pointdata.__dict__["_frame"] = None
    loaded = PolyData.from_dict(mesh.to_dict())
    assert np.allclose(loaded.pointdata._frame._origo, [1.0, 2.0, 3.0])
    assert loaded["free"].pointdata._frame is None
    assert_same_mesh(mesh, loaded)


def test_cells_without_topology():
    mesh = PolyData(PointData(x=np.random.rand(8, 3)))
    mesh["empty"] = PolyData(celldata=H8())
    loaded = PolyData.from_dict(mesh.to_dict())
    assert len(loaded["empty"].celldata) == 0
    assert type(loaded["empty"].celldata) is H8
