"""
An inferred spec is the narrowest one that fits the first value (§3.2 of
design/data-model-proposal.md, "An inferred spec ...").
"""

import numpy as np
import pytest

from sigmaepsilon.mesh.data.fields import (
    FieldHost,
    FieldSpec,
    complete_spec,
    infer_spec,
)

from .conftest import N_CELLS, N_POINTS


def test_point_data(points):
    spec = infer_spec(np.zeros((N_POINTS, 2), dtype=bool), points)
    assert spec == FieldSpec(kind="array", dtype="bool", shape=(2,))
    assert spec.location is None


def test_point_data_has_no_locations(points):
    with pytest.raises(ValueError, match="point data has no locations"):
        infer_spec(np.zeros(N_POINTS), points, location="node")


def test_cell_data_defaults_to_cell(cells):
    spec = infer_spec(np.full(N_CELLS, 20.0), cells)
    assert spec == FieldSpec(kind="scalar", location="cell", dtype="float64")


def test_node(cells):
    spec = infer_spec(np.zeros((N_CELLS, 8)), cells, location="node")
    assert (spec.kind, spec.location, spec.shape) == ("scalar", "node", ())


def test_master(cells, gauss8):
    spec = infer_spec(np.zeros((N_CELLS, 8, 4)), cells, location="master", at=gauss8)
    assert (spec.kind, spec.shape) == ("array", (4,))
    assert np.allclose(spec.at, gauss8)
    reduced = infer_spec(
        np.zeros((N_CELLS, 1, 4)), cells, location="master", at=np.zeros((1, 3))
    )
    assert len(reduced.at) == 1


def test_master_needs_points_of_the_cell_type(cells, gauss8):
    with pytest.raises(ValueError, match="needs the points"):
        infer_spec(np.zeros((N_CELLS, 8)), cells, location="master")
    with pytest.raises(ValueError, match="3 master coordinates"):
        infer_spec(np.zeros((N_CELLS, 8)), cells, location="master", at=gauss8[:, :2])
    with pytest.raises(ValueError, match='location="master"'):
        infer_spec(np.zeros(N_CELLS), cells, at=gauss8)


def test_a_single_number_is_uniform(cells):
    spec = infer_spec(20.0, cells)
    assert spec == FieldSpec(kind="scalar", location="cell", dtype="float64")


def test_ambiguous_first_write_takes_the_narrowest_spec():
    # on 3 cells, (3,) is one scalar per cell, not one 3-vector for every cell
    host = FieldHost(n_items=3, cell_data=True, nodes_per_cell=8)
    assert infer_spec(np.zeros(3), host).kind == "scalar"


def test_uniform_array_needs_a_spec(cells):
    with pytest.raises(ValueError, match="spec="):
        infer_spec(np.zeros(3), cells)


def test_complete_spec(cells, gauss8):
    spec = FieldSpec(kind="array", location="master")
    done = complete_spec(
        spec, np.zeros((N_CELLS, 8, 4), dtype="float32"), cells, at=gauss8
    )
    assert done.complete
    assert (done.dtype, done.shape, len(done.at)) == ("float32", (4,), 8)
    # a given dtype is kept
    spec = FieldSpec(kind="scalar", location="cell", dtype="float64")
    assert complete_spec(spec, np.zeros(N_CELLS, dtype="float32"), cells) is spec
