"""
Section 2.4 of the data model proposal: Awkward is mostly used as a dict of
regular columns.

These tests pinned the behaviour of 3.6. P3 (per-field columns) and P4 (frame
storage) changed it.
"""

import numpy as np
import pytest

from sigmaepsilon.mesh import PolyData, CartesianFrame
from sigmaepsilon.mesh.cells import L2

pytestmark = pytest.mark.audit("2.4")


def test_shared_frame_is_stored_once():
    frame = CartesianFrame(dim=3)
    topology = np.stack([np.arange(30), np.arange(1, 31)], axis=1)

    cells = L2(topology=topology, frames=frame)

    # 3.6 stored 30 copies, 2160 bytes; the expanded array is a view now
    assert cells.frames.shape == (30, 3, 3)
    assert cells._frames_.form == "shared"
    assert cells._frames_.nbytes == 72
    assert np.shares_memory(cells.frames, cells._frames_.axes)


def test_blocks_with_different_fields_export_as_optional_types(
    mixed_mesh: PolyData,
):
    mixed_mesh["Solids"].celldata["mark"] = np.ones(2)

    _, cells = mixed_mesh.to_ak()

    assert "mark: ?float64" in str(cells.type)
