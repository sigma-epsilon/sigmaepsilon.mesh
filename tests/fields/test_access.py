"""
The access API of the core fields and the user fields: `Fields`, `CoreFields` and
`UserFields` over the storage of a data holder (§3.2 and §3.4 of
design/data-model-proposal.md). The examples of §3.2 are rewritten here against the
storage alone; P3.4 runs them on `PointData` and `CellData`.
"""

import pickle
from collections.abc import MutableMapping

import numpy as np
import pytest
from sigmaepsilon.math.linalg import ReferenceFrame, Vector

from sigmaepsilon.mesh.data.fields import FieldSpec, FieldStore

from .conftest import N_CELLS, N_POINTS


@pytest.fixture
def pd(points) -> FieldStore:
    return FieldStore(
        lambda: points, core={"x": FieldSpec(kind="array", shape=(3,), dtype="float64")}
    )


@pytest.fixture
def cd(cells) -> FieldStore:
    core = {
        "topology": FieldSpec(kind="array", location="cell", shape=(8,), dtype="int64"),
        "density": FieldSpec(kind="scalar", location="cell", dtype="float64"),
    }
    return FieldStore(lambda: cells, core=core)


def test_examples_of_section_3_2(pd, cd, gauss8):
    nP, nE = N_POINTS, N_CELLS

    # specs inferred from the first write
    pd.data["flags"] = np.zeros((nP, 2), dtype=bool)
    assert pd.data.spec("flags") == FieldSpec(kind="array", dtype="bool", shape=(2,))
    cd.data["temperature"] = np.full(nE, 20.0)
    assert cd.data.spec("temperature").location == "cell"
    cd.data.set("nodal_t", np.zeros((nE, 8)), location="node")
    with pytest.raises(ValueError, match="point data has no locations"):
        pd.data.set("t", np.zeros(nP), location="node")

    # later writes are validated against the spec
    with pytest.raises(ValueError):
        cd.data["temperature"] = np.zeros(nE + 1)
    with pytest.raises(ValueError):
        pd.data["flags"] = np.zeros((nP, 3), dtype=bool)

    # uniform: one value stands in for every cell
    cd.data["t_ref"] = 20.0
    assert cd.data.get("t_ref").shape == (nE,)
    assert cd.data.get("t_ref", resolve=False).shape == ()
    assert cd.data.spec("t_ref") == FieldSpec(
        kind="scalar", location="cell", dtype="float64"
    )

    # values at points given in master coordinates
    cd.data.set("state", np.zeros((nE, 8, 4)), location="master", at=gauss8)
    cd.data.set(
        "state_reduced", np.zeros((nE, 1, 4)), location="master", at=np.zeros((1, 3))
    )
    with pytest.raises(ValueError):
        cd.data["state"] = np.zeros((nE, 4, 4))

    # a spec given explicitly
    spec = FieldSpec(
        kind="array", location="master", at=gauss8.tolist(), shape=(4,), dtype="float64"
    )
    cd.data.set("state_f64", np.zeros((nE, 8, 4), dtype="float32"), spec=spec)
    assert cd.data["state_f64"].dtype == np.float64

    with pytest.raises(TypeError):
        cd.data["v"] = Vector(np.zeros((nE, 3)), frame=ReferenceFrame(dim=3))


def test_user_fields_are_a_mutable_mapping(cd):
    data = cd.data
    assert isinstance(data, MutableMapping)
    data["a"] = np.zeros(N_CELLS)
    data["b"] = 1.0
    assert list(data) == ["a", "b"] and len(data) == 2 and "a" in data
    assert dict(data.items()).keys() == {"a", "b"}
    del data["a"]
    assert list(data) == ["b"]
    with pytest.raises(KeyError):
        data["a"]
    with pytest.raises(KeyError):
        del data["a"]
    assert data.get("a") is None and data.get("a", 5) == 5
    assert data.pop("b").shape == (N_CELLS,)
    assert len(data) == 0


def test_deleting_a_field_removes_its_spec(cd):
    cd.data["a"] = np.zeros(N_CELLS)
    del cd.data["a"]
    cd.data["a"] = np.zeros((N_CELLS, 3))  # declared again with another spec
    assert cd.data.spec("a").shape == (3,)


def test_spec_is_fixed_by_the_first_write(cd):
    cd.data["a"] = np.zeros(N_CELLS)
    with pytest.raises(ValueError, match="remove the field"):
        cd.data.set(
            "a", np.zeros(N_CELLS), spec=FieldSpec(kind="scalar", dtype="float32")
        )
    with pytest.raises(ValueError, match="location 'cell'"):
        cd.data.set("a", np.zeros((N_CELLS, 8)), location="node")
    # the same spec again is fine
    cd.data.set("a", np.ones(N_CELLS), spec=cd.data.spec("a"))


def test_spec_without_location_on_cell_data(cd):
    cd.data.set("a", np.zeros(N_CELLS), spec=FieldSpec(kind="scalar"))
    assert cd.data.spec("a") == FieldSpec(
        kind="scalar", location="cell", dtype="float64"
    )
    with pytest.raises(ValueError, match="differs from the location"):
        cd.data.set(
            "b",
            np.zeros(N_CELLS),
            spec=FieldSpec(kind="scalar", location="cell"),
            location="node",
        )


def test_explicit_spec_for_a_uniform_vector():
    from sigmaepsilon.mesh.data.fields import FieldHost

    store = FieldStore(lambda: FieldHost(n_items=3, cell_data=True))
    store.data.set(
        "u", np.array([1.0, 0.0, 0.0]), spec=FieldSpec(kind="array", shape=(3,))
    )
    assert store.data.is_uniform("u")
    assert store.data["u"].shape == (3, 3)


def test_reads_share_memory_unless_copied(cd):
    a = np.zeros(N_CELLS)
    cd.data["a"] = a
    assert np.shares_memory(cd.data["a"], a)
    cd.data["a"][0] = 1.0
    assert a[0] == 1.0
    copy = cd.data.get("a", copy=True)
    copy[1] = 2.0
    assert cd.data["a"][1] == 0.0


def test_a_cast_value_is_stored_as_a_new_array(cd):
    a = np.zeros(N_CELLS, dtype="float32")
    cd.data.set("a", a, spec=FieldSpec(kind="scalar", dtype="float64"))
    assert not np.shares_memory(cd.data["a"], a)


def test_expanded_uniform_value_is_read_only(cd):
    cd.data["t"] = 20.0
    expanded = cd.data["t"]
    assert not expanded.flags.writeable
    with pytest.raises(ValueError):
        expanded[0] = 1.0
    copy = cd.data.get("t", copy=True)
    copy[0] = 1.0  # a copy is an ordinary array
    assert cd.data.get("t", resolve=False) == 20.0


def test_uniform_is_a_form_of_the_value_not_of_the_spec(cd):
    cd.data["t"] = 20.0
    assert cd.data.is_uniform("t")
    cd.data["t"] = np.arange(N_CELLS, dtype=float)
    assert not cd.data.is_uniform("t")
    cd.data["t"] = 1.0
    assert cd.data.is_uniform("t")


def test_core_fields(cd):
    core = cd.core
    assert core["density"] is None  # declared, no value yet
    assert core.get("density") is None
    assert list(core) == [] and "density" not in core
    core.set("density", 7850.0)
    assert core["density"].shape == (N_CELLS,) and list(core) == ["density"]
    assert core.spec("topology").shape == (8,)
    with pytest.raises(KeyError, match="not a core field"):
        core.set("temperature", 1.0)
    with pytest.raises(ValueError):
        core.set("topology", np.zeros((N_CELLS, 4), dtype=int))
    # deleting clears the value, the field stays declared
    del core["density"]
    assert core["density"] is None and "density" not in core


def test_core_and_user_fields_are_separate(cd):
    # a user field may have the name of a core field (§3.1)
    cd.core.set("density", 1.0)
    cd.data["density"] = np.zeros((N_CELLS, 2))
    assert cd.core["density"].shape == (N_CELLS,)
    assert cd.data["density"].shape == (N_CELLS, 2)
    assert (
        cd.data.spec("density").kind == "array"
        and cd.core.spec("density").kind == "scalar"
    )
    del cd.data["density"]
    assert list(cd.data) == [] and list(cd.core) == ["density"]


def test_names_are_strings(cd):
    with pytest.raises(TypeError, match="strings"):
        cd.data[1] = 1.0
    assert 1 not in cd.data


def test_pickle(cd, cells):
    cd.core.set("density", 7850.0)
    cd.data["a"] = np.arange(N_CELLS, dtype=float)
    again = pickle.loads(pickle.dumps(cd))
    again._host = lambda: cells  # set again by the holder
    assert again.data.spec("a") == cd.data.spec("a")
    assert np.allclose(again.data["a"], cd.data["a"])
    assert again.core["density"].shape == (N_CELLS,)
