"""
A nested `Schema` per data class, merged by the metaclass (§3.5 of
design/data-model-proposal.md).
"""

import json
import warnings

import numpy as np
import pytest

import sigmaepsilon.mesh
from sigmaepsilon.mesh.data.fields import FieldHost, FieldSpec, FieldStore
from sigmaepsilon.mesh.data.meta import ABC_Data, DataMeta
from sigmaepsilon.mesh.data.schema import Schema, find_package

# the fields declared in this module belong to it, see `find_package`
__schema_version__ = 7


class Holder(ABC_Data):
    """A data holder with the storage of P3.2, as P3.4 gives `PointData` and `CellData`."""

    n = 4

    def __init__(self, **values):
        host = FieldHost(n_items=self.n, cell_data=True)
        self._store = FieldStore(lambda: host, core=type(self).Schema.fields())
        for name, value in values.items():
            setattr(self, name, value)

    @property
    def core(self):
        return self._store.core


class Base(Holder):
    class Schema:
        topology = FieldSpec(kind="array", location="cell", dtype="int64")
        activity = FieldSpec(kind="scalar", location="cell", dtype="bool")


class Fem(Base):
    class Schema:
        C = FieldSpec(kind="array", location="cell", shape=(6, 6))
        K = FieldSpec(kind="array", location="cell", persist=False)
        density = FieldSpec(kind="scalar", location="cell")


class Plain(Fem):
    """No schema of its own: inherits the merged one unchanged."""


def test_fields_are_merged_bases_first():
    assert list(Base.Schema.fields()) == ["topology", "activity"]
    assert list(Fem.Schema.fields()) == ["topology", "activity", "C", "K", "density"]
    assert Plain.Schema.fields() == Fem.Schema.fields()
    assert issubclass(Fem.Schema, Schema)
    assert Holder.Schema.fields() == {}


def test_declared_schema_is_replaced():
    assert Fem.Schema.__qualname__ == "Fem.Schema"
    assert Fem.Schema.spec("C").shape == (6, 6)


def test_owners():
    owner = Fem.Schema.owner("K")
    assert owner.cls is Fem
    assert (owner.package, owner.version) == (__name__, 7)
    assert Fem.Schema.owner("topology").cls is Base


def test_mesh_has_a_schema_version():
    assert isinstance(sigmaepsilon.mesh.__schema_version__, int)
    assert find_package("sigmaepsilon.mesh.data.celldata") == (
        "sigmaepsilon.mesh",
        sigmaepsilon.mesh.__schema_version__,
    )


def test_to_json():
    stored = json.loads(Fem.Schema.to_json())
    assert list(stored) == list(Fem.Schema.fields())
    assert stored["K"]["spec"]["persist"] is False
    assert stored["K"]["owner"] == {
        "class": f"{__name__}.Fem",
        "package": __name__,
        "version": 7,
    }
    assert FieldSpec.model_validate(stored["C"]["spec"]) == Fem.Schema.spec("C")


def test_generated_properties():
    topo = np.zeros((4, 8), dtype=int)
    cd = Fem(topology=topo, density=7850.0)
    assert cd.topology is cd.core["topology"]
    assert cd.density.shape == (4,)  # uniform: one value for every cell
    assert cd.K is None  # declared, no value yet
    cd.C = np.tile(np.eye(6), (4, 1, 1))
    assert cd.core.spec("C").dtype == "float64"
    with pytest.raises(ValueError):
        cd.C = np.zeros((4, 3, 3))
    assert isinstance(Fem.__dict__["density"], property)
    assert "topology" not in Fem.__dict__  # inherited from Base
    assert "core field 'density'" in Fem.density.__doc__


def test_reused_name_raises():
    with pytest.raises(TypeError, match="'topology' is already declared by Base"):

        class Broken(Fem):
            class Schema:
                topology = FieldSpec(kind="array", location="cell")


def test_changed_spec_counts_as_reuse():
    with pytest.raises(TypeError, match="already declared by Fem"):

        class Broken(Fem):
            class Schema:
                density = FieldSpec(kind="scalar", location="cell", dtype="float32")


def test_clash_with_an_attribute_raises():
    with pytest.raises(TypeError, match="would hide the attribute 'core'"):

        class Broken(Base):
            class Schema:
                core = FieldSpec(kind="scalar", location="cell")

    with pytest.raises(TypeError, match="would hide the attribute 'n'"):

        class Broken2(Base):
            class Schema:
                n = FieldSpec(kind="scalar", location="cell")


def test_diamond_is_allowed():
    class Left(Base):
        class Schema:
            left = FieldSpec(kind="scalar", location="cell")

    class Right(Base):
        class Schema:
            right = FieldSpec(kind="scalar", location="cell")

    class Both(Left, Right):
        pass

    assert list(Both.Schema.fields()) == ["topology", "activity", "left", "right"]
    assert Both.Schema.owner("topology").cls is Base


def test_siblings_with_the_same_name_clash_only_when_combined():
    class A(Base):
        class Schema:
            damage = FieldSpec(kind="scalar", location="cell")

    class B(Base):
        class Schema:
            damage = FieldSpec(kind="scalar", location="cell")

    with pytest.raises(
        TypeError, match="two fields called 'damage', declared by A and B"
    ):

        class AB(A, B):
            pass


def test_schema_declares_fields_only():
    with pytest.raises(TypeError, match="is not a FieldSpec"):

        class Broken(Base):
            class Schema:
                density = 1.0

    with pytest.raises(TypeError, match="underscore"):

        class Broken2(Base):
            class Schema:
                _hidden = FieldSpec(kind="scalar", location="cell")


def test_fields_need_a_schema_version():
    namespace = {
        "__module__": "nowhere.at.all",
        "Schema": type("Schema", (), {"x": FieldSpec(kind="scalar")}),
    }
    with pytest.raises(TypeError, match="__schema_version__"):
        DataMeta("Orphan", (ABC_Data,), namespace)
    # without fields of its own, a class needs no version
    DataMeta("Orphan", (Fem,), {"__module__": "nowhere.at.all"})


def test_attr_map_of_another_package_warns():
    namespace = {"__module__": __name__, "_attr_map_": {"x": "_x"}}
    with pytest.warns(DeprecationWarning, match="_attr_map_"):
        DataMeta("Old", (ABC_Data,), namespace)


def test_classes_of_mesh_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        DataMeta(
            "Internal",
            (ABC_Data,),
            {"__module__": "sigmaepsilon.mesh.data.meta", "_attr_map_": {}},
        )
