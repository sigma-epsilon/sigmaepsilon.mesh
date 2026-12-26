"""
The errors and the less common paths of the specs, the storage, the schemas and the
exports of fields (§3.2, §3.4 and §3.5 of design/data-model-proposal.md).
"""

import sys
import types

import numpy as np
import pytest
from sigmaepsilon.math.linalg import ReferenceFrame

from sigmaepsilon.mesh import CartesianFrame, PointData, PolyData
from sigmaepsilon.mesh.cells import H8, L2
from sigmaepsilon.mesh.data.fields import (
    FieldSpec,
    FieldStore,
    complete_spec,
    item_shape,
)
from sigmaepsilon.mesh.data.schema import _declared_specs, find_package
from sigmaepsilon.mesh.grid import grid

from .conftest import N_CELLS


def _store(host, **core):
    return FieldStore(lambda: host, core)


def test_an_open_shape_can_be_given_explicitly():
    assert FieldSpec(kind="array", shape=None).shape is None


def test_node_fields_need_the_number_of_nodes(cells):
    host = type(cells)(n_items=N_CELLS, cell_data=True)
    with pytest.raises(ValueError, match="number of nodes"):
        item_shape(FieldSpec(kind="scalar", location="node"), host)


def test_master_fields_need_their_points(cells):
    with pytest.raises(ValueError, match="needs the points"):
        item_shape(FieldSpec(kind="scalar", location="master"), cells)


def test_points_of_master_fields(cells, gauss8):
    spec = FieldSpec(kind="scalar", location="master")
    with pytest.raises(ValueError, match="needs the points"):
        complete_spec(spec, np.zeros((N_CELLS, 8)), cells)
    with pytest.raises(ValueError, match=r"an \(nS, dim\) array"):
        complete_spec(spec, np.zeros((N_CELLS, 8)), cells, at=gauss8[0])

    fixed = complete_spec(spec, np.zeros((N_CELLS, 8)), cells, at=gauss8)
    with pytest.raises(ValueError, match="differs from the points of the spec"):
        complete_spec(fixed, np.zeros((N_CELLS, 8)), cells, at=gauss8 / 2)
    with pytest.raises(ValueError, match='only for fields with location="master"'):
        complete_spec(FieldSpec(kind="scalar", location="cell"), 0.0, cells, at=gauss8)


def test_spec_of_a_field_without_value(cells):
    store = _store(cells, a=FieldSpec(kind="scalar", location="cell"))
    assert store.spec("a", core=True) == FieldSpec(kind="scalar", location="cell")
    with pytest.raises(KeyError):
        store.spec("a", core=False)


def test_only_declared_fields_are_core_fields(cells):
    store = _store(cells)
    with pytest.raises(KeyError, match="is not a core field"):
        store.write("a", np.zeros(N_CELLS), core=True)


def test_a_frame_doesnt_fix_the_number_of_items(cells):
    store = FieldStore(lambda: cells)
    with pytest.raises(TypeError, match="frames are not fields"):
        store.write("frame", ReferenceFrame(dim=3), core=False)
    assert store.n_items is None


def test_later_writes_keep_the_points_of_a_master_field(cells, gauss8):
    store = FieldStore(lambda: cells)
    store.write("s", np.zeros((N_CELLS, 8)), core=False, location="master", at=gauss8)
    store.write("s", np.ones((N_CELLS, 8)), core=False, at=gauss8)
    with pytest.raises(ValueError, match="differs from the points of the field"):
        store.write("s", np.ones((N_CELLS, 8)), core=False, at=gauss8 / 2)


def test_uniformity_of_a_field_without_value(cells):
    store = FieldStore(lambda: cells)
    with pytest.raises(KeyError):
        store.data.is_uniform("a")


def test_schema_version_must_be_an_int(monkeypatch):
    module = types.ModuleType("_schema_version_test")
    module.__schema_version__ = "1"
    monkeypatch.setitem(sys.modules, module.__name__, module)
    with pytest.raises(TypeError, match="must be an int"):
        find_package(module.__name__)


def test_schema_must_be_a_class():
    class Holder:
        pass

    assert _declared_specs(Holder, None) == {}
    with pytest.raises(TypeError, match="Schema must be a class"):
        _declared_specs(Holder, object())


def test_export_without_fields_is_empty():
    assert len(L2().to_ak()) == 0


def test_merged_blocks_with_given_defaults():
    coords, topology = grid(size=(2, 1, 1), shape=(2, 1, 1), eshape="H8")
    frame = CartesianFrame(dim=3)
    mesh = PolyData(PointData(x=coords, frame=frame))
    mesh["A"] = PolyData(H8(topology=topology[:1], frames=frame))
    mesh["B"] = PolyData(H8(topology=topology[1:], frames=frame))
    mesh["A"].celldata["temperature"] = np.array([5.0])

    mesh = mesh.to_standard_form(default_cell_fields={"temperature": 0.0})
    temperature = np.concatenate(
        [b.celldata["temperature"] for b in mesh.cellblocks(inclusive=True)]
    )
    assert np.allclose(np.sort(temperature), [0.0, 5.0])


def test_export_of_a_mesh_without_blocks():
    points, cells = PolyData().to_ak()
    assert len(points) == 0 and len(cells) == 0
