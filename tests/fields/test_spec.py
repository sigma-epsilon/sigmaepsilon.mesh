"""
`FieldSpec`: one spec type for core fields and user fields (§3.2 of
design/data-model-proposal.md, "One spec type for every field").
"""

import numpy as np
import pytest
from pydantic import ValidationError

from sigmaepsilon.mesh.data.fields import FieldSpec


def test_json_round_trip(gauss8):
    spec = FieldSpec(
        kind="array",
        location="master",
        at=gauss8,
        shape=(4,),
        dtype=np.float32,
        default=0.0,
        persist=False,
    )
    again = FieldSpec.model_validate_json(spec.model_dump_json())
    assert again == spec
    assert again.shape == (4,) and again.dtype == "float32"
    assert np.allclose(again.at, gauss8)


def test_scalar_has_no_component_axes():
    assert FieldSpec(kind="scalar").shape == ()
    with pytest.raises(ValidationError, match="no component axes"):
        FieldSpec(kind="scalar", shape=(3,))


def test_array_shape():
    assert FieldSpec(kind="array", shape=3).shape == (3,)
    assert FieldSpec(kind="array").shape is None  # fixed by the first write
    with pytest.raises(ValidationError, match="at least one component axis"):
        FieldSpec(kind="array", shape=())
    with pytest.raises(ValidationError, match="positive"):
        FieldSpec(kind="array", shape=(0, 3))


def test_dtype_is_normalized_and_numeric():
    assert FieldSpec(kind="scalar", dtype=float).dtype == "float64"
    assert FieldSpec(kind="scalar", dtype="i4").dtype == "int32"
    with pytest.raises(ValidationError, match="numbers or booleans"):
        FieldSpec(kind="scalar", dtype=object)


def test_at_only_for_master_fields(gauss8):
    with pytest.raises(ValidationError, match='location="master"'):
        FieldSpec(kind="scalar", location="cell", at=gauss8)
    with pytest.raises(ValidationError, match=r"\(nS, dim\)"):
        FieldSpec(kind="scalar", location="master", at=[0.0, 0.0, 0.0])


def test_spec_is_fixed():
    spec = FieldSpec(kind="scalar", location="cell", dtype="float64")
    with pytest.raises(ValidationError):
        spec.dtype = "float32"
    with pytest.raises(ValidationError):
        FieldSpec(kind="scalar", unit="K")  # no other options


def test_complete():
    assert FieldSpec(kind="scalar", dtype="float64").complete
    assert not FieldSpec(kind="scalar").complete
    assert not FieldSpec(kind="array", dtype="float64").complete
    assert not FieldSpec(kind="scalar", location="master", dtype="float64").complete
