"""
Old names of keywords, properties and class attributes, and cell types written for the
two-layer cells of the versions before 3.6. They work until 4.0 and warn on behalf of
the caller.
"""

import numpy as np
import pytest

from sigmaepsilon.mesh import PointCloud, PointData, PolyData
from sigmaepsilon.mesh.cells import H8, L2, Q4
from sigmaepsilon.mesh.data import CellData, CellData2d, CellData3d
from sigmaepsilon.mesh.data.meta import DataMeta

X = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
TOPOLOGY = np.array([[0, 1, 2, 3]])


@pytest.fixture
def mesh() -> PolyData:
    return PolyData(PointData(x=X), Q4(topology=TOPOLOGY))


def single_warning(record, *texts) -> bool:
    messages = [str(r.message) for r in record]
    assert len(messages) == 1, messages
    assert record[0].filename == __file__
    assert all(text in messages[0] for text in (*texts, "removed in 4.0"))
    return True


# ------------------------------------------------------------------- keywords


def test_keywords_of_the_data_classes():
    with pytest.warns(DeprecationWarning) as record:
        pd = PointData(coords=X)
    assert single_warning(record, "PointData(coords=...)", "PointData(x=...)")
    assert np.array_equal(pd.x, X)

    with pytest.warns(DeprecationWarning) as record:
        cd = Q4(topo=TOPOLOGY)
    assert single_warning(record, "Q4(topo=...)", "Q4(topology=...)")
    assert np.array_equal(cd.connectivity, TOPOLOGY)

    with pytest.warns(DeprecationWarning) as record:
        cd = L2(topology=TOPOLOGY[:, :2], areas=2.0)
    assert single_warning(record, "L2(areas=...)", "L2(A=...)")
    assert np.array_equal(cd.A, [2.0])


def test_keywords_of_the_mesh():
    pd, cd = PointData(x=X), Q4(topology=TOPOLOGY)

    with pytest.warns(DeprecationWarning) as record:
        mesh = PolyData(pd=pd)
    assert single_warning(record, "PolyData(pd=...)", "PolyData(pointdata=...)")
    assert mesh.pointdata is pd

    with pytest.warns(DeprecationWarning) as record:
        mesh = PolyData(cd=cd)
    assert single_warning(record, "PolyData(cd=...)", "PolyData(celldata=...)")
    assert mesh.celldata is cd


def test_both_names_of_a_keyword():
    with pytest.raises(TypeError, match="Use 'x' only"):
        PointData(x=X, coords=X)
    with pytest.raises(TypeError, match="Use 'topology' only"):
        Q4(topology=TOPOLOGY, topo=TOPOLOGY)
    with pytest.raises(TypeError, match="Use 'A' only"):
        L2(topology=TOPOLOGY[:, :2], A=1.0, areas=1.0)


def test_the_warning_points_at_the_caller_of_a_subclass():
    namespace = {"PointData": PointData}
    source = (
        "class Points(PointData):\n"
        "    def __init__(self, *args, **kwargs):\n"
        "        super().__init__(*args, **kwargs)\n"
    )
    exec(compile(source, "elsewhere.py", "exec"), namespace)

    with pytest.warns(DeprecationWarning) as record:
        namespace["Points"](coords=X)
    assert single_warning(record, "Points(coords=...)")


def test_the_warning_points_at_a_constructor_that_uses_the_old_name():
    class Model:
        def __init__(self):
            self.points = PointData(coords=X)

    with pytest.warns(DeprecationWarning) as record:
        Model()
    assert single_warning(record)


# ----------------------------------------------------------------- properties


def test_properties(mesh: PolyData):
    cells = mesh.celldata

    for owner, old, expected in (
        (mesh, "pd", mesh.pointdata),
        (mesh, "cd", cells),
        (cells, "pd", cells.pointdata),
        (cells, "db", cells),
        (cells, "nodes", cells.connectivity),
        (cells, "has_nodes", True),
    ):
        with pytest.warns(DeprecationWarning) as record:
            value = getattr(owner, old)
        assert single_warning(record, f".{old}`")
        assert value is expected

    with pytest.warns(DeprecationWarning) as record:
        cells.nodes = TOPOLOGY[:, ::-1]
    assert single_warning(record, "CellData.nodes`", "CellData.connectivity`")
    assert np.array_equal(cells.connectivity, TOPOLOGY[:, ::-1])


def test_nested_data_is_the_block_itself(mesh: PolyData):
    with pytest.warns(DeprecationWarning):
        mesh.celldata.db["load"] = np.array([3.0])
        assert "connectivity" in mesh.celldata.db.db.fields

    assert mesh.celldata["load"] == [3.0]


def test_setting_the_data(mesh: PolyData):
    other = Q4(topology=TOPOLOGY[:, ::-1].copy())

    with pytest.warns(DeprecationWarning):
        mesh.celldata.db = other

    assert np.array_equal(mesh.celldata.connectivity, other.connectivity)


# ----------------------------------------------------------- class attributes


def test_class_of_the_point_data():
    class Points(PointData):
        pass

    with pytest.warns(DeprecationWarning) as record:

        class Mesh(PolyData):
            _point_class_ = Points

    assert single_warning(record, "Mesh._point_class_", "pointdata_class")
    assert Mesh.pointdata_class is Points

    with pytest.warns(DeprecationWarning):
        assert Mesh._point_class_ is Points
    with pytest.warns(DeprecationWarning):
        assert PolyData._point_class_ is PointData


def test_class_of_the_point_cloud():
    class Cloud(PointCloud):
        pass

    with pytest.warns(DeprecationWarning):

        class OldMesh(PolyData):
            _point_array_class_ = Cloud

    class Points(PointData):
        pointcloud_class = Cloud

    assert type(OldMesh(PointData(x=X)).points()) is Cloud
    assert type(PolyData(Points(x=X)).points()) is Cloud
    assert type(Points(x=X).pointcloud()) is Cloud
    assert type(PolyData(PointData(x=X)).points()) is PointCloud
    with pytest.warns(DeprecationWarning):
        assert PolyData._point_array_class_ is PointCloud


# ------------------------------------------------------------- merged classes


def test_setters_of_a_cell_block_reach_the_data(mesh: PolyData):
    # until 3.6 these only set an attribute of the outer layer
    mesh.celldata.t = 2.0
    mesh.celldata.activity = np.array([False])

    assert mesh.celldata.volume() == pytest.approx(2.0)
    assert {"t", "activity"} <= set(mesh.celldata.fields)


def test_shallow_copy_shares_the_data(mesh: PolyData):
    mesh.celldata._note = "a"
    result = mesh.celldata.__copy__()

    assert type(result) is Q4 and result._note == "a"
    assert result.container is None and mesh.celldata.container is mesh
    assert result.connectivity is mesh.celldata.connectivity
    # the fields are set independently
    result.t = 2.0
    assert not mesh.celldata.has_thickness


def test_dimension_of_the_geometry_is_checked():
    assert issubclass(Q4, CellData2d) and issubclass(H8, CellData3d)

    with pytest.raises(TypeError, match="base class of 2d cells"):

        class Wrong(CellData2d):
            Geometry = H8.Geometry


@pytest.mark.filterwarnings(
    r"ignore:`Data._wrapped` is deprecated:DeprecationWarning",
    r"ignore:Calling `to_numpy\(\)`:DeprecationWarning",
)
class TestTwoLayerCells:
    """What `solid.fem` did before it was ported to the merged classes."""

    @pytest.fixture
    def cell_class(self):
        class Meta(DataMeta):
            pass

        with pytest.warns(DeprecationWarning, match="_attr_map_"):

            class Data(CellData):
                _attr_map_ = {"activity": "_activity_", "density": "_density_"}

                @property
                def density(self):
                    return self._wrapped["_density_"].to_numpy()

                @density.setter
                def density(self, value):
                    self._wrapped["_density_"] = value

        class Mixin:
            def areas(self):
                return 2 * super().areas()

        with pytest.warns(DeprecationWarning, match="data_class"):

            class Element(Mixin, CellData, metaclass=Meta):
                data_class = Data
                Geometry = Q4.Geometry

                def __init__(self, *args, density=None, **kwargs):
                    super().__init__(*args, **kwargs)
                    if density is not None:
                        self.db.density = density

                def mass(self):
                    return float(np.sum(self.db.density * self.areas()))

        class Derived(Element):
            pass

        return Derived, Data

    def test_in_a_mesh(self, cell_class):
        Element, Data = cell_class
        cells = Element(topology=TOPOLOGY, density=np.array([3.0]))
        mesh = PolyData(PointData(x=X), cells)

        assert type(cells.db) is Data and isinstance(cells, CellData)
        assert mesh.celldata is cells
        assert cells.mass() == pytest.approx(6.0)
        assert np.array_equal(mesh.topology().to_numpy(), TOPOLOGY)
        assert np.array_equal(cells.density, [3.0])
        assert np.array_equal(cells.db.id, cells.id)

    def test_attribute_map_is_the_one_of_the_data(self, cell_class):
        Element, _ = cell_class
        cells = Element(topology=TOPOLOGY)
        cells.activity = np.array([False])

        assert "_activity_" in cells._wrapped.fields and not cells.db.activity[0]

    def test_deepcopy(self, cell_class):
        Element, Data = cell_class
        cells = Element(topology=TOPOLOGY, density=np.array([3.0]))
        mesh = PolyData(PointData(x=X), cells).deepcopy()

        assert type(mesh.celldata) is Element and type(mesh.celldata.db) is Data
        mesh.celldata.db.density = np.array([5.0])
        assert cells.db.density == [3.0]
