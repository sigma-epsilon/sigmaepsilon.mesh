"""
The point and cell data of the library on the new storage (P3.4 of
``design/data-model-implementation-plan.md``): their core fields, the user fields and
the item count.
"""

import copy
import pickle

import numpy as np
import pytest

from sigmaepsilon.mesh import CartesianFrame, PointData, PolyData
from sigmaepsilon.mesh.cells import H8, L2, Q4, T3
from sigmaepsilon.mesh.data import CellData
from sigmaepsilon.mesh.data.fields import FieldSpec
from sigmaepsilon.mesh.grid import grid

# the fields declared here are owned by this module
__schema_version__ = 1


@pytest.fixture
def box():
    coords, topology = grid(size=(2, 1, 1), shape=(2, 1, 1), eshape="H8")
    frame = CartesianFrame(dim=3)
    return PointData(x=coords, frame=frame), H8(topology=topology, frames=frame)


def test_schemas_of_the_library():
    assert list(PointData.Schema.fields()) == ["x", "activity", "id"]
    assert list(CellData.Schema.fields()) == ["connectivity", "activity", "id", "ndf"]
    assert list(L2.Schema.fields())[-1] == "A"
    assert list(Q4.Schema.fields())[-1] == "t"
    assert "t" not in H8.Schema.fields() and "A" not in H8.Schema.fields()
    assert CellData.Schema.owner("connectivity").package == "sigmaepsilon.mesh"


def test_core_and_user_fields_are_apart(box):
    points, cells = box
    points["temperature"] = np.full(len(points), 20.0)
    cells.data["id"] = np.array([10, 11])

    assert list(points.core) == ["x"] and list(points.data) == ["temperature"]
    assert list(cells.core) == ["connectivity"] and list(cells.data) == ["id"]
    assert cells.id is None and np.array_equal(cells.data["id"], [10, 11])


def test_core_fields_are_reached_through_their_properties(box):
    points, cells = box

    assert cells.connectivity is cells.core["connectivity"]
    assert points.x is points.core.get("x")
    assert cells.core.spec("connectivity").shape == (8,)
    assert cells.core.spec("connectivity").dtype == "int64"


def test_values_are_validated(box):
    points, cells = box

    with pytest.raises(ValueError):
        cells.activity = np.ones(3, dtype=bool)
    with pytest.raises(TypeError):
        cells.activity = np.ones(2)
    with pytest.raises(ValueError):
        cells.connectivity = cells.connectivity[:1]
    with pytest.raises(KeyError, match="not a core field"):
        cells.core.set("temperature", 1.0)


def test_the_first_write_of_the_primary_field_fixes_the_number_of_items():
    cells = H8()
    assert len(cells) == 0 and cells.connectivity is None

    # only uniform values fit before
    cells.activity = True
    with pytest.raises(ValueError):
        cells.data["load"] = np.arange(3)

    cells.connectivity = np.zeros((3, 8), dtype=int)
    cells.data["load"] = np.arange(3)
    assert len(cells) == 3 and np.all(cells.activity)


def test_uniform_core_fields():
    cells = T3(topology=np.array([[0, 1, 2], [1, 2, 3]]), t=0.5, activity=True)

    assert cells.core.is_uniform("t") and cells.core.is_uniform("activity")
    assert np.array_equal(cells.t, [0.5, 0.5])
    assert cells.core.get("t", resolve=False) == 0.5
    assert not cells.t.flags.writeable


def test_constructor_keywords_are_the_names_of_the_schema():
    topology = np.array([[0, 1], [1, 2]])

    cells = L2(connectivity=topology, A=np.array([1.0, 2.0]))

    assert np.array_equal(cells.connectivity, topology)
    assert np.array_equal(cells.A, [1.0, 2.0])
    with pytest.raises(TypeError, match="one of 'topology' and 'connectivity'"):
        L2(topology=topology, connectivity=topology)


def test_topology_is_a_method():
    topology = np.array([[0, 1], [1, 2]])
    cells = L2(topology=topology)

    assert np.array_equal(cells.topology().to_numpy(), cells.connectivity)


def test_nodal_distribution_factors_are_a_node_field(box):
    _, cells = box
    cells.ndf = np.full((2, 8), 0.5)

    assert cells.core.spec("ndf").location == "node"
    with pytest.raises(ValueError):
        cells.ndf = np.full((2, 4), 0.5)


def test_frames_are_not_fields(box):
    _, cells = box

    assert cells.has_frames and cells.frames.shape == (2, 3, 3)
    assert "frames" not in cells.core and "frames" not in cells.data


def test_defaults_of_the_specs_are_set_at_creation():
    class Cells(T3):
        class Schema:
            density = FieldSpec(kind="scalar", location="cell", default=7850.0)

    cells = Cells(topology=np.array([[0, 1, 2], [1, 2, 3]]))
    other = Cells(topology=np.array([[0, 1, 2]]), density=np.array([1.0]))

    assert cells.core.is_uniform("density")
    assert np.array_equal(cells.density, [7850.0, 7850.0])
    assert np.array_equal(other.density, [1.0])


@pytest.mark.parametrize("how", ["pickle", "deepcopy", "copy"])
def test_copies_keep_the_fields(box, how):
    points, cells = box
    points["temperature"] = np.arange(len(points), dtype=float)
    mesh = PolyData(points, cells)

    if how == "pickle":
        result = pickle.loads(pickle.dumps(mesh))
    elif how == "deepcopy":
        result = copy.deepcopy(mesh)
    else:
        result = PolyData(copy.copy(points), copy.copy(cells))

    assert np.array_equal(result.pointdata["temperature"], points["temperature"])
    assert np.array_equal(result.celldata.connectivity, cells.connectivity)
    assert result.volume() == pytest.approx(mesh.volume())
    # the host of the store is the copy
    result.celldata.activity = np.array([True, False])
    assert cells.activity is None


def test_deleting_a_core_field_clears_its_value_and_spec():
    frame = CartesianFrame(dim=3)
    coords, topo = grid(size=(1, 1), shape=(2, 1), eshape="Q4")
    cd = PolyData(PointData(x=coords, frame=frame), Q4(topology=topo, frames=frame)).celldata
    cd.t = np.array([0.1, 0.2])
    del cd.core["t"]
    assert cd.t is None and "t" not in cd.core
    assert cd.core.spec("t") == Q4.Schema.spec("t")
    cd.t = 0.5  # the cleared field takes a uniform value now
    assert cd.t.tolist() == [0.5, 0.5]

    with pytest.raises(KeyError, match="has no value"):
        del cd.core["ndf"]
    with pytest.raises(KeyError, match="not a core field"):
        del cd.core["nope"]
    with pytest.raises(ValueError, match="primary field"):
        del cd.core["connectivity"]


class _Results(Q4):
    """A cell type with a core field whose shape and dtype are left open."""

    label = "Q4_results_test"

    class Schema:
        K = FieldSpec(kind="array", location="cell")
        T = FieldSpec(kind="array", location="cell", dtype="float64")
        S = FieldSpec(kind="array", location="cell", shape=(3,))


def test_open_parts_of_a_declared_spec_follow_the_values():
    frame = CartesianFrame(dim=3)
    coords, topo = grid(size=(1, 1), shape=(2, 1), eshape="Q4")
    cd = PolyData(PointData(x=coords, frame=frame), _Results(topology=topo, frames=frame)).celldata
    cd.K = np.zeros((2, 8, 8))
    cd.K = np.zeros((2, 8))  # the shape is open: a full matrix, then a diagonal
    assert cd.core.spec("K").shape == (8,)
    cd.K = np.zeros((2, 8), dtype=bool)  # a safe cast keeps the dtype
    assert cd.core.spec("K").dtype == "float64"
    cd.K = np.zeros((2, 8), dtype=complex)  # the dtype is open too
    assert cd.core.spec("K").dtype == "complex128"

    # what the declaration fixes still holds
    cd.T = np.zeros((2, 3))
    with pytest.raises(TypeError):
        cd.T = np.zeros((2, 3), dtype=complex)
    cd.S = np.zeros((2, 3))
    with pytest.raises(ValueError):
        cd.S = np.zeros((2, 4))
    with pytest.raises(ValueError):
        cd.K = np.zeros((3, 8))  # one value per cell
    with pytest.raises(ValueError):
        cd.connectivity = np.zeros((2, 3), dtype=int)  # the primary field is fixed


def test_arrays_among_the_keywords_are_user_fields():
    import awkward as ak

    x = np.zeros((2, 3))
    points = PointData(x=x, T=np.ones(2), note="not an array", U=np.ones(3))
    assert list(points.data) == ["T"]

    cells = L2(topology=np.array([[0, 1]]), load=np.array([2.0]), U=np.ones(3))
    assert list(cells.data) == ["load"]

    del cells["load"]
    assert "load" not in cells

    # a regular Awkward array given as a field is stored as a NumPy array
    cells = L2(topology=np.array([[0, 1]]), fields={"k": ak.Array([[1.0, 2.0]])})
    assert type(cells.data["k"]) is np.ndarray and cells.data["k"].shape == (1, 2)


def test_the_coordinates_are_checked():
    with pytest.raises(ValueError, match="Coordinates must be specified"):
        PointData("x")
    with pytest.raises(TypeError, match="as a NumPy array"):
        PointData(x=[[0.0, 0.0, 0.0]])
