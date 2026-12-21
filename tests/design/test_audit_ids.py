"""
Section 2.6 of the data model proposal: ids depend on where a block sits in the
tree. They come from the index managers of the root, are rewritten when a block
joins a tree and deleted when it leaves.

These tests pin today's behaviour. P5.1 (ids from per-block offsets) changes it.
"""

import numpy as np
import pytest

from sigmaepsilon.mesh import PolyData, PointData, CartesianFrame
from sigmaepsilon.mesh.cells import H8

pytestmark = pytest.mark.audit("2.6")


def test_ids_come_from_the_index_managers_of_the_root(mixed_mesh: PolyData):
    assert np.all(mixed_mesh["Solids"].celldata.id == [0, 1])
    assert np.all(mixed_mesh["Beams"].celldata.id == np.arange(2, 9))
    assert np.all(mixed_mesh.pointdata.id == np.arange(12))
    assert mixed_mesh.cim.next == 9
    assert mixed_mesh["Solids"].cim is None


def test_leaving_the_tree_deletes_the_stored_ids(mixed_mesh: PolyData):
    beams = mixed_mesh["Beams"]

    del mixed_mesh["Beams"]

    assert "_id" not in beams.celldata.fields
    assert sorted(mixed_mesh.cim.queue) == list(range(2, 9))


def test_joining_a_tree_rewrites_the_stored_ids(mixed_mesh: PolyData):
    beams = mixed_mesh["Beams"]
    del mixed_mesh["Beams"]
    frame = CartesianFrame(dim=3)
    other = PolyData(PointData(x=np.zeros((24, 3)), frame=frame))
    other["Solids"] = PolyData(H8(topology=np.arange(24).reshape(3, 8), frames=frame))

    other["Beams"] = beams

    assert np.all(beams.celldata.id == np.arange(3, 10))


def test_ids_are_unique_after_renumbering(mixed_mesh: PolyData):
    # the queue of the manager has the ids of the deleted block
    del mixed_mesh["Solids"]
    mixed_mesh.to_standard_form()
    frame = CartesianFrame(dim=3)

    mixed_mesh["New"] = PolyData(H8(topology=np.arange(8).reshape(1, 8), frames=frame))

    assert np.all(mixed_mesh["Beams"].celldata.id == np.arange(7))
    assert np.all(mixed_mesh["New"].celldata.id == [7])


def test_block_with_ids_set_by_the_user_can_leave(mixed_mesh: PolyData):
    beams = mixed_mesh["Beams"]
    beams.celldata.id = np.arange(100, 107)

    del mixed_mesh["Beams"]

    assert mixed_mesh.cim.queue == []
