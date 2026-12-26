"""
The less common paths of the storage API of version 3.6, which keeps working in 3.x
with a warning (section 1.4 of ``design/data-model-implementation-plan.md``): item
and attribute access by internal name, the stand-in of the Awkward record
(``_wrapped``), ragged user fields, the ``_dbkey_*`` class attributes, `AkWrapper`
and the two-layer cells of `data_class`.
"""

import awkward as ak
import numpy as np
import pytest
from sigmaepsilon.math.linalg.sparse import csr_matrix

from sigmaepsilon.mesh import CartesianFrame, PointData, PolyData
from sigmaepsilon.mesh.cells import H8, Q4
from sigmaepsilon.mesh.data import CellData
from sigmaepsilon.mesh.data.akwrapper import AkWrapper
from sigmaepsilon.mesh.data.compat import LegacyRecord, as_legacy_array, ragged_value
from sigmaepsilon.mesh.data.meta import DataMeta
from sigmaepsilon.mesh.grid import grid

pytestmark = pytest.mark.filterwarnings(
    "ignore::DeprecationWarning", "ignore::FutureWarning"
)

RAGGED = [[0.0], [0.0, 1.0]]


@pytest.fixture
def cell_class():
    # a cell type as solid.fem 1.x writes them, without properties for its fields
    class Element(H8):
        _attr_map_ = {"K": "_K"}

    return Element


@pytest.fixture
def cells(cell_class):
    coords, topology = grid(size=(2, 1, 1), shape=(2, 1, 1), eshape="H8")
    frame = CartesianFrame(dim=3)
    cells = cell_class(topology=topology, frames=frame)
    PolyData(PointData(x=coords, frame=frame), cells)
    return cells


def test_item_access_by_internal_name(cells):
    with pytest.warns(DeprecationWarning, match=r"Element\['_K'\]"):
        cells["_K"] = np.ones((2, 3))
    assert cells["K"].shape == (2, 3)
    with pytest.warns(DeprecationWarning, match=r"Element\['_K'\]"):
        del cells["_K"]
    assert "K" not in cells
    with pytest.raises(KeyError):
        cells["nope"]
    with pytest.raises(KeyError):
        del cells["nope"]


def test_item_access_needs_names(cells):
    with pytest.raises(TypeError, match="field names are strings"):
        del cells[0]
    assert 0 not in cells


def test_deleting_user_fields(cells):
    cells["a"] = np.ones(2)
    del cells["a"]
    cells["r"] = RAGGED
    del cells["r"]
    assert "a" not in cells and "r" not in cells


def test_a_new_field_that_doesnt_fit_raises(cells):
    with pytest.raises(ValueError):
        cells["a"] = np.ones(5)
    assert "a" not in cells


def test_ragged_fields(cells):
    with pytest.warns(FutureWarning, match="is ragged"):
        cells["r"] = RAGGED
    with pytest.warns(FutureWarning, match="as the attribute"):
        assert cells.r.tolist() == RAGGED
    assert cells._wrapped["r"].tolist() == RAGGED
    assert cells._export_spec("r") is None
    cells["a"] = np.ones(2)
    cells["a"] = RAGGED
    assert "a" not in cells.data and cells["a"].tolist() == RAGGED
    with pytest.raises(ValueError, match="has 3 values, but there are 2 items"):
        cells["q"] = [[0.0], [0.0, 1.0], [1.0]]


def test_ragged_fields_fix_the_number_of_items():
    holder = AkWrapper()
    holder["r"] = RAGGED
    assert len(holder) == 2 and holder.fields == ["r"]


def test_attribute_access(cells):
    cells._wrapped["_K"] = np.ones((2, 3))
    with pytest.warns(FutureWarning, match="Reading the user field 'K'"):
        assert cells.K.shape == (2, 3)
    with pytest.warns(FutureWarning, match="attribute of the Awkward record"):
        assert len(cells.layout) == 2
    with pytest.raises(AttributeError, match="has no attribute 'nope'"):
        cells.nope
    with pytest.raises(AttributeError):
        cells._nope
    with pytest.raises(AttributeError):
        object.__new__(type(cells)).nope


def test_exports_by_name(cells):
    with pytest.raises(KeyError):
        cells._export_read("nope")
    assert cells._export_spec("frames") is None


def test_nodal_distribution_factors_under_a_name(cells):
    cells.set_nodal_distribution_factors(np.ones((2, 8)), key="w")
    assert cells["w"].shape == (2, 8)
    with pytest.warns(DeprecationWarning, match="internal name '_ndf'"):
        cells.set_nodal_distribution_factors(2 * np.ones((2, 8)), key="_ndf")
    assert np.allclose(cells.ndf, 2)


def test_record_reads_and_deletes(cells):
    record = cells._wrapped
    cells["r"] = RAGGED
    assert record["connectivity"].shape == (2, 8)
    with pytest.raises(KeyError):
        record["nope"]
    with pytest.raises(KeyError):
        del record["nope"]
    del record["r"]
    del record["_frames"]
    assert "r" not in cells and cells._frames_ is None


def test_record_writes(cells):
    record = cells._wrapped
    record["_K"] = np.ones((2, 3))
    record["_K"] = record["_K"]
    assert cells["K"].shape == (2, 3)
    with pytest.raises(ValueError, match="this Awkward array is jagged"):
        record["_activity"] = ak.Array([[True], [True, False]])
    with pytest.raises(TypeError, match="field names are strings"):
        record[0] = 1


def test_record_as_awkward(cells):
    record = cells._wrapped
    assert len(list(record)) == 2
    assert len(record[[]]) == 0
    assert record.to_list()[0]["_topology"] == cells.connectivity[0].tolist()
    assert record._topology.shape == (2, 8)
    assert len(record.layout) == 2
    with pytest.raises(AttributeError):
        record.__nope__


def test_records_set_as_a_whole(cell_class, cells):
    cells["w"] = np.ones(2)
    other = cell_class(topology=cells.connectivity)
    other._wrapped = None
    assert other.fields == []
    for record in (cells, cells._wrapped):
        other._wrapped = record
        assert np.array_equal(other.connectivity, cells.connectivity)
        assert np.array_equal(other["w"], cells["w"])
    with pytest.raises(TypeError, match="expected an Awkward array of records"):
        other._wrapped = 5


def test_legacy_arrays():
    array = as_legacy_array(np.arange(3.0))
    assert type(np.sum(array)) is np.float64
    assert type(np.sqrt(as_legacy_array(np.float64(4.0)))) is np.float64
    # NumPy 1 calls it without `return_scalar`
    assert type(array.__array_wrap__(np.array(3.0))) is np.float64
    assert type(array.__array_wrap__(np.arange(2.0))) is np.ndarray
    assert ragged_value([object(), object()]) is None
    assert isinstance(LegacyRecord(AkWrapper()), LegacyRecord)


def test_cell_data_keywords(cell_class, cells):
    topology = cells.connectivity
    other = cell_class(topology=topology, i=np.array([5, 6]), w=np.ones(2))
    assert other.id.tolist() == [5, 6] and "w" in other.fields
    with pytest.raises(TypeError, match="'frames' must be"):
        cell_class(topology=topology, frames="frame")
    with pytest.raises(ValueError, match="Expected one frame or 2 frames, got 3"):
        cell_class(topology=topology, frames=np.zeros((3, 3, 3)))


def test_point_data_keywords():
    x = np.zeros((4, 3))
    points = PointData(x=x, frame=CartesianFrame(dim=3), w=np.ones(4))
    assert points.fields == ["x", "w"]


@pytest.mark.parametrize(
    "cls, names",
    [
        (H8, ["nodes", "frames", "areas", "thickness", "activity", "ndf", "id"]),
        (PointData, ["id", "x", "activity"]),
    ],
)
def test_names_of_the_attribute_map(cls, names):
    for name in names:
        with pytest.warns(DeprecationWarning, match=f"_dbkey_{name}_"):
            assert isinstance(getattr(cls, f"_dbkey_{name}_"), str)


def test_akwrapper():
    holder = AkWrapper(a=np.ones(3))
    assert holder.fields == ["a"]
    assert isinstance(holder.db, LegacyRecord)
    assert AkWrapper(wrap=holder._wrapped).fields == ["a"]


def test_frames_and_ragged_fields_of_two_layer_cells():
    with pytest.warns(DeprecationWarning, match="data_class"):

        class Element(CellData, metaclass=type("Meta", (DataMeta,), {})):
            data_class = Q4
            Geometry = Q4.Geometry

    cells = Element(topology=np.array([[0, 1, 2, 3]]))
    cells._frames_ = np.eye(3)[None]
    assert cells._frames_.shape == (1, 3, 3)
    assert cells._ragged_ == {}


def test_pull_with_dense_factors():
    coords, topology = grid(size=(2, 1, 1), shape=(2, 1, 1), eshape="H8")
    frame = CartesianFrame(dim=3)
    cells = H8(topology=topology, frames=frame)
    mesh = PolyData(PointData(x=coords, frame=frame), cells)
    cells.data.set("t", np.ones(2), location="cell")
    ndf = np.full((2, 8), 0.5)
    dense = mesh.pointdata.pull("t", ndf=ndf)
    assert np.allclose(dense, mesh.pointdata.pull("t", ndf=csr_matrix(ndf)))
