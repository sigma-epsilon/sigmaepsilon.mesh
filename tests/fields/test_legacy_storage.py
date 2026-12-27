"""
The storage API of version 3.6 keeps working in 3.x with a warning (section 1.4 of
``design/data-model-implementation-plan.md``): code written for 3.6, such as the
released `sigmaepsilon.solid.fem` 1.x, reads and writes the fields under the internal
names of the attribute maps, through ``_wrapped`` and ``_dbkey_*``.
"""

import pickle
import warnings

import awkward as ak
import numpy as np
import pytest

from sigmaepsilon.mesh import CartesianFrame, PointData, PolyData
from sigmaepsilon.mesh.cells import H8, L2
from sigmaepsilon.mesh.data.compat import LegacyArray
from sigmaepsilon.mesh.grid import grid

pytestmark = pytest.mark.filterwarnings(
    r"ignore:.*_wrapped. is deprecated:DeprecationWarning",
    r"ignore:.*_dbkey_.* is deprecated:DeprecationWarning",
    r"ignore:.*_attr_map_. is deprecated:DeprecationWarning",
    r"ignore:Calling .to_numpy\(\).:DeprecationWarning",
)


@pytest.fixture
def cell_class():
    # a cell type as solid.fem 1.x writes them
    class Element(H8):
        _attr_map_ = {"K": "_K", "density": "_density"}

        @property
        def K(self):
            return self._wrapped[self.__class__._attr_map_["K"]].to_numpy()

        @K.setter
        def K(self, value):
            self._wrapped[self.__class__._attr_map_["K"]] = value

        @property
        def has_K(self):
            return self.__class__._attr_map_["K"] in self._wrapped.fields

    return Element


@pytest.fixture
def mesh(cell_class) -> PolyData:
    coords, topology = grid(size=(2, 1, 1), shape=(2, 1, 1), eshape="H8")
    frame = CartesianFrame(dim=3)
    cells = cell_class(topology=topology, frames=frame)
    return PolyData(PointData(x=coords, frame=frame), cells)


def test_wrapped_warns():
    cells = H8(topology=np.zeros((1, 8), dtype=int))

    with pytest.warns(DeprecationWarning, match=r"`H8._wrapped` is deprecated"):
        cells._wrapped
    with pytest.warns(DeprecationWarning, match=r"`H8._dbkey_nodes_` is deprecated"):
        assert H8._dbkey_nodes_ == "_topology"


def test_record_without_fields_is_none():
    assert H8()._wrapped is None


def test_internal_names_of_the_core_fields(mesh: PolyData):
    cells = mesh.celldata
    record = cells._wrapped

    assert record.fields == ["_topology", "_frames", "_id"]
    assert np.array_equal(record["_topology"].to_numpy(), cells.connectivity)
    assert np.array_equal(record[H8._dbkey_id_].to_numpy(), cells.id)
    assert np.array_equal(record["_frames"].to_numpy(), cells.frames)
    assert "_topology" in record and len(record) == 2

    record["_activity"] = np.array([True, False])
    assert np.array_equal(cells.activity, [True, False])
    del record["_activity"]
    assert cells.activity is None


def test_fields_of_a_subclass(mesh: PolyData):
    cells = mesh.celldata
    assert not cells.has_K

    cells.K = np.ones((2, 24, 24))

    assert cells.has_K and cells.K.shape == (2, 24, 24)
    # stored as a user field under its public name
    assert list(cells.data) == ["K"]
    assert "K" in cells.fields and "_K" in cells._wrapped.fields
    # written again with another shape, as the record allowed
    cells.K = np.ones((2, 3))
    assert cells.K.shape == (2, 3)
    del cells._wrapped["_K"]
    assert not cells.has_K


def test_reads_return_arrays_with_to_numpy(mesh: PolyData):
    value = mesh.celldata._wrapped["_topology"]

    assert isinstance(value, LegacyArray)
    with pytest.warns(DeprecationWarning, match=r"`to_numpy\(\)`"):
        assert type(value.to_numpy()) is np.ndarray
    assert type(value + 1) is np.ndarray


def test_a_record_is_set_as_a_whole(mesh: PolyData):
    cells = mesh.celldata
    subset = cells._wrapped[["_topology", "_id"]]
    assert isinstance(subset, ak.Array)

    other = H8(topology=np.zeros((2, 8), dtype=int))
    other._wrapped = subset

    assert np.array_equal(other.connectivity, cells.connectivity)
    # the ids of the record are not loaded, they are computed in a mesh
    assert other.id is None
    assert not other.has_frames


def test_awkward_record_as_data(mesh: PolyData):
    record = ak.zip(
        {"_topology": mesh.celldata.connectivity, "load": np.ones(2)}, depth_limit=1
    )

    cells = H8(wrap=record)

    assert np.array_equal(cells.connectivity, mesh.celldata.connectivity)
    assert np.array_equal(cells["load"], [1.0, 1.0])


def test_item_access_by_internal_and_public_names(mesh: PolyData):
    points = mesh.pointdata

    with pytest.warns(DeprecationWarning, match=r"use `PointData.x`"):
        assert np.array_equal(points["__x"], points.x)
    with pytest.warns(DeprecationWarning, match=r"use `PointData.x`"):
        assert np.array_equal(points["x"], points.x)
    assert "x" in points and "__x" in points


def test_string_access_by_internal_name(mesh: PolyData):
    cells = mesh.celldata

    with pytest.warns(DeprecationWarning) as record:
        topology = cells.db["_topology"]
    messages = [str(w.message) for w in record]
    assert any("`CellData.db` is deprecated" in m for m in messages)
    assert any("use `Element.connectivity`" in m for m in messages)
    assert np.array_equal(topology, cells.connectivity)
    with pytest.warns(DeprecationWarning, match=r"use `Element.connectivity`"):
        assert np.array_equal(cells["_topology"], cells.connectivity)


def test_internal_names_are_not_user_fields(mesh: PolyData):
    points, cells = mesh.pointdata, mesh.celldata

    with pytest.raises(ValueError, match=r"use `PointData.x`, or another name"):
        points.data["__x"] = np.ones(len(points))
    with pytest.raises(ValueError, match=r"use `Element.connectivity`"):
        cells.data["_topology"] = np.ones(2)
    # an entry of the attribute map of a subclass
    with pytest.raises(ValueError, match=r"use `Element.data\['K'\]`"):
        cells.data.set("_K", np.ones(2))
    with pytest.raises(ValueError, match="internal name of the core field 'id'"):
        cells["_id"] = np.zeros(2, dtype=int)
    assert list(cells.data) == []

    # the public names and other names are free
    points.data["x"] = np.ones(len(points))
    cells.data["_nodes"] = np.ones(2)
    assert np.array_equal(points.data["x"], np.ones(len(points)))
    assert list(cells.data) == ["_nodes"]


def test_the_attribute_map_of_a_subclass_wins():
    # mesh 3.6 merged the maps so that the base class won
    class Element(L2):
        _attr_map_ = {"activity": "_activity_"}

    cells = Element(topology=np.array([[0, 1]]), activity=np.array([False]))

    assert Element._attr_map_["activity"] == "_activity_"
    assert np.array_equal(cells._wrapped["_activity_"], [False])
    assert "_activity_" in cells._wrapped.fields
    assert "_activity" not in cells._wrapped.fields


def test_ragged_user_fields(mesh: PolyData):
    points = mesh.pointdata
    values = [[1.0]] * 6 + [[1.0, 2.0]] * 6

    with pytest.warns(FutureWarning, match="ragged"):
        points["ragged"] = values

    assert isinstance(points["ragged"], ak.Array)
    assert points["ragged"].to_list() == values
    assert "ragged" in points.fields and "ragged" not in points.data
    del points["ragged"]
    assert "ragged" not in points


def test_pickle_of_version_3_6():
    # the state of a 3.6 instance holds the Awkward record
    record = ak.zip({"_topology": np.array([[0, 1]]), "_areas": [2.0]}, depth_limit=1)
    cells = L2.__new__(L2)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cells.__setstate__({"_wrapped": record, "_pointdata": None, "_container": None})

    assert np.array_equal(cells.connectivity, [[0, 1]])
    assert np.array_equal(cells.A, [2.0])
    assert pickle.loads(pickle.dumps(cells)).A == [2.0]


def test_item_assignment_replaces_a_field_of_another_spec(mesh: PolyData):
    cells = mesh.celldata
    cells["load"] = np.ones(2)

    with pytest.raises(ValueError):
        cells.data["load"] = np.ones((2, 8))
    with pytest.warns(FutureWarning, match="replaces the field"):
        cells["load"] = np.ones((2, 8))
    assert cells.data.spec("load").location == "cell"
    assert cells["load"].shape == (2, 8)
    with pytest.raises(TypeError):
        cells["load"] = "a"
    assert cells["load"].shape == (2, 8)
