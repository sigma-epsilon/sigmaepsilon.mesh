"""
Every write is validated against the spec of its field, and the shape of a value
decides whether it is uniform (§3.2 of design/data-model-proposal.md, "The same
rules for core fields and user fields" and "Uniform fields").
"""

import numpy as np
import pytest
from sigmaepsilon.math.linalg import ReferenceFrame, Vector

from sigmaepsilon.mesh.data.fields import FieldSpec, item_shape, validate_value

from .conftest import N_CELLS, N_POINTS


def test_item_axes_per_location(points, cells, gauss8):
    assert item_shape(FieldSpec(kind="scalar"), points) == (N_POINTS,)
    assert item_shape(FieldSpec(kind="scalar", location="cell"), cells) == (N_CELLS,)
    assert item_shape(FieldSpec(kind="scalar", location="node"), cells) == (N_CELLS, 8)
    master = FieldSpec(kind="scalar", location="master", at=gauss8[:2])
    assert item_shape(master, cells) == (N_CELLS, 2)


def test_one_value_per_item(cells):
    spec = FieldSpec(kind="scalar", location="cell", dtype="float64")
    array, uniform = validate_value(np.zeros(N_CELLS), spec, cells)
    assert array.shape == (N_CELLS,) and not uniform
    with pytest.raises(ValueError, match=r"shape \(8,\)"):
        validate_value(np.zeros(N_CELLS + 1), spec, cells)


def test_component_shape(points):
    spec = FieldSpec(kind="array", dtype="bool", shape=(2,))
    with pytest.raises(ValueError, match=r"\(27, 2\)"):
        validate_value(np.zeros((N_POINTS, 3), dtype=bool), spec, points)


def test_sample_points(cells, gauss8):
    spec = FieldSpec(
        kind="array", location="master", at=gauss8, shape=(4,), dtype="float64"
    )
    validate_value(np.zeros((N_CELLS, 8, 4)), spec, cells)
    with pytest.raises(ValueError, match=r"\(8, 8, 4\)"):
        validate_value(np.zeros((N_CELLS, 4, 4)), spec, cells)


def test_uniform_values(cells):
    scalar = FieldSpec(kind="scalar", location="cell", dtype="float64")
    array, uniform = validate_value(20.0, scalar, cells)
    assert uniform and array.shape == ()
    vector = FieldSpec(kind="array", location="cell", shape=(3,), dtype="float64")
    array, uniform = validate_value([1.0, 0.0, 0.0], vector, cells)
    assert uniform and array.shape == (3,)
    # the next write may give one value per item again
    _, uniform = validate_value(np.zeros((N_CELLS, 3)), vector, cells)
    assert not uniform


def test_neither_uniform_nor_one_per_item_raises(cells):
    # an (8,) value for a scalar node field of H8 cells is not repeated for every cell
    spec = FieldSpec(kind="scalar", location="node", dtype="float64")
    with pytest.raises(ValueError, match="a single value"):
        validate_value(np.zeros(8), spec, cells)


def test_safe_casts_only(cells, gauss8):
    spec = FieldSpec(
        kind="array", location="master", at=gauss8, shape=(4,), dtype="float64"
    )
    array, _ = validate_value(np.zeros((N_CELLS, 8, 4), dtype="float32"), spec, cells)
    assert array.dtype == np.float64
    ints = FieldSpec(kind="scalar", location="cell", dtype="int32")
    with pytest.raises(TypeError, match="losing information"):
        validate_value(np.zeros(N_CELLS), ints, cells)
    validate_value(np.zeros(N_CELLS, dtype="int16"), ints, cells)


def test_spec_must_be_complete(cells):
    with pytest.raises(ValueError, match="not complete"):
        validate_value(
            np.zeros(N_CELLS), FieldSpec(kind="scalar", location="cell"), cells
        )


def test_location_must_fit_the_host(points, cells):
    with pytest.raises(ValueError, match="point data has no locations"):
        validate_value(
            np.zeros(N_POINTS),
            FieldSpec(kind="scalar", location="cell", dtype="float64"),
            points,
        )
    with pytest.raises(ValueError, match="needs a location"):
        validate_value(
            np.zeros(N_CELLS), FieldSpec(kind="scalar", dtype="float64"), cells
        )


def test_vectors_tensors_and_frames_are_rejected(cells):
    frame = ReferenceFrame(dim=3)
    spec = FieldSpec(kind="array", location="cell", shape=(3,), dtype="float64")
    with pytest.raises(TypeError, match="no vector or tensor fields"):
        validate_value(Vector(np.zeros((N_CELLS, 3)), frame=frame), spec, cells)
    with pytest.raises(TypeError, match="frames are not fields"):
        validate_value(frame, spec, cells)


def test_strings_are_rejected(cells):
    spec = FieldSpec(kind="scalar", location="cell", dtype="float64")
    with pytest.raises(TypeError, match="numbers or booleans"):
        validate_value(np.array(["a"] * N_CELLS), spec, cells)
