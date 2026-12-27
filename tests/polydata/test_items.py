"""
The items of a `PolyData` are blocks (section 5, point 3 of the data model plan): in
3.8 any other item warns, from 4.0 on it raises a `TypeError` (P6.6).
"""

import warnings

import numpy as np
import pytest

from sigmaepsilon.deepdict import DeepDict
from sigmaepsilon.mesh import PointData, PolyData
from sigmaepsilon.mesh.cells import L2


@pytest.fixture
def mesh() -> PolyData:
    return PolyData(PointData(x=np.array([[0.0, 0, 0], [1, 0, 0]])))


@pytest.mark.parametrize("value", [5, "note", np.zeros(2), DeepDict()])
def test_an_item_that_is_not_a_block_warns(mesh: PolyData, value):
    with pytest.warns(FutureWarning, match="raise a TypeError") as record:
        mesh["note"] = value
    assert record[0].filename == __file__
    assert dict.__getitem__(mesh, "note") is value  # still stored in 3.x


def test_a_nested_item_that_is_not_a_block_warns(mesh: PolyData):
    with pytest.warns(FutureWarning, match="'note' of a PolyData is a int"):
        mesh["A", "note"] = 5
    assert isinstance(mesh["A"], PolyData)


def test_a_keyword_that_is_not_a_block_warns():
    with pytest.warns(FutureWarning, match="'note' of a PolyData is a str") as record:
        PolyData(note="text")
    assert record[0].filename == __file__


def test_blocks_do_not_warn(mesh: PolyData):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mesh["A", "Part1"] = PolyData(L2(topology=np.array([[0, 1]]), A=1.0))
        mesh["B"] = PolyData()
        PolyData(part=PolyData())


def test_a_frame_keyword_names_the_points():
    from sigmaepsilon.mesh import CartesianFrame

    with pytest.warns(FutureWarning, match="Give the frame to the points"):
        mesh = PolyData(frame=CartesianFrame(dim=3))
    assert "frame" in mesh  # stored as an item in 3.x


def test_a_copy_does_not_warn_again(mesh: PolyData):
    with pytest.warns(FutureWarning):
        mesh["note"] = 5
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = mesh.copy()
    assert dict.__getitem__(result, "note") == 5
