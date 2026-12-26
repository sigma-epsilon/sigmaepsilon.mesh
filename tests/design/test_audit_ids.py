"""
Section 2.6 of the data model proposal: ids depended on where a block sits in the
tree. Until 3.7 they came from the index managers of the root, were rewritten when
a block joined a tree and deleted when it left.

P5.1 changed it (§3.7): the ids are computed from per-block offsets in tree order,
and moving a block changes no stored data.
"""

import numpy as np
import pytest

from sigmaepsilon.mesh import PolyData, PointData, CartesianFrame
from sigmaepsilon.mesh.cells import H8

pytestmark = pytest.mark.audit("2.6")


def test_ids_come_from_the_offsets_of_the_blocks(mixed_mesh: PolyData):
    assert np.all(mixed_mesh["Solids"].celldata.id == [0, 1])
    assert np.all(mixed_mesh["Beams"].celldata.id == np.arange(2, 9))
    assert np.all(mixed_mesh.pointdata.id == np.arange(12))
    # nothing is stored
    assert not mixed_mesh["Beams"].celldata._store.has_value("id", True)
    assert not mixed_mesh.pointdata._store.has_value("id", True)


def test_leaving_the_tree_keeps_the_stored_arrays(mixed_mesh: PolyData):
    beams = mixed_mesh["Beams"]
    stored = beams.celldata._store.keys()

    del mixed_mesh["Beams"]

    assert beams.is_root()
    assert np.all(beams.celldata.id == np.arange(7))
    assert beams.celldata._store.keys() == stored
    assert mixed_mesh.number_of_cells() == 2


def test_joining_a_tree_gives_the_ids_of_the_new_place(mixed_mesh: PolyData):
    beams = mixed_mesh["Beams"]
    del mixed_mesh["Beams"]
    frame = CartesianFrame(dim=3)
    other = PolyData(PointData(x=np.zeros((24, 3)), frame=frame))
    other["Solids"] = PolyData(H8(topology=np.arange(24).reshape(3, 8), frames=frame))

    other["Beams"] = beams

    assert np.all(beams.celldata.id == np.arange(3, 10))


def test_ids_follow_the_tree_order(mixed_mesh: PolyData):
    del mixed_mesh["Solids"]
    frame = CartesianFrame(dim=3)

    mixed_mesh["New"] = PolyData(H8(topology=np.arange(8).reshape(1, 8), frames=frame))

    assert np.all(mixed_mesh["Beams"].celldata.id == np.arange(7))
    assert np.all(mixed_mesh["New"].celldata.id == [7])


def test_ids_set_by_the_user_are_kept_with_a_warning(mixed_mesh: PolyData):
    beams = mixed_mesh["Beams"]
    with pytest.warns(DeprecationWarning, match="it is removed in 4.0"):
        beams.celldata.id = np.arange(100, 107)

    del mixed_mesh["Beams"]

    assert np.all(beams.celldata.id == np.arange(100, 107))
