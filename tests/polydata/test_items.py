"""
The items of a `PolyData` are blocks (section 5, point 3 of the data model plan): from
4.0 on any other item raises a `TypeError`, and reading a missing key raises a
`KeyError` that names close matches (P6.6).
"""

import warnings

import numpy as np
import pytest

from sigmaepsilon.deepdict import DeepDict
from sigmaepsilon.mesh import CartesianFrame, PointData, PolyData
from sigmaepsilon.mesh.cells import L2


@pytest.fixture
def mesh() -> PolyData:
    return PolyData(PointData(x=np.array([[0.0, 0, 0], [1, 0, 0]])))


@pytest.mark.parametrize("value", [5, "note", np.zeros(2), DeepDict()])
def test_an_item_that_is_not_a_block_raises(mesh: PolyData, value):
    with pytest.raises(TypeError, match="block.config.attrs"):
        mesh["note"] = value
    assert "note" not in mesh


def test_a_nested_item_that_is_not_a_block_raises(mesh: PolyData):
    with pytest.raises(TypeError, match="'note' of a PolyData is a int"):
        mesh["A", "note"] = 5


def test_a_keyword_that_is_not_a_block_raises():
    with pytest.raises(TypeError, match="'note' of a PolyData is a str"):
        PolyData(note="text")


def test_blocks_do_not_warn(mesh: PolyData):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mesh["A", "Part1"] = PolyData(L2(topology=np.array([[0, 1]]), A=1.0))
        mesh["B"] = PolyData()
        PolyData(part=PolyData())
    assert mesh["A", "Part1"].address == ["A", "Part1"]


def test_a_frame_keyword_names_the_points():
    with pytest.raises(TypeError, match="Give the frame to the points"):
        PolyData(frame=CartesianFrame(dim=3))


def test_a_missing_key_raises_with_close_matches(mesh: PolyData):
    mesh["Solids"] = PolyData()
    mesh["Shells"] = PolyData()
    with pytest.raises(
        KeyError, match=r"No block 'Solds' in the root \(did you mean 'Solids'\?\)"
    ):
        mesh["Solds"]
    assert list(mesh.keys()) == ["Solids", "Shells"]


def test_a_missing_key_without_close_matches(mesh: PolyData):
    with pytest.raises(
        KeyError, match="No block 'X' in the root. Create nested blocks"
    ):
        mesh["X"]


def test_a_missing_nested_key_names_its_block(mesh: PolyData):
    mesh["A", "Part1"] = PolyData()
    with pytest.raises(
        KeyError, match=r"No block 'Part2' in \['A'\] \(did you mean 'Part1'"
    ):
        mesh["A", "Part2"]
    with pytest.raises(KeyError, match="No block 'Part2'"):
        mesh["A"]["Part2"]


def test_a_missing_key_that_is_not_a_string(mesh: PolyData):
    mesh[1] = PolyData()
    with pytest.raises(KeyError, match="No block 2 in the root. Create"):
        mesh[2]


def test_a_missing_key_of_a_locked_mesh_raises_a_key_error(mesh: PolyData):
    mesh["A"] = PolyData()
    mesh.lock()
    with pytest.raises(KeyError, match="No block 'B'"):
        mesh["B"]


def test_a_copy_keeps_the_blocks(mesh: PolyData):
    mesh["A", "Part1"] = PolyData()
    result = mesh.copy()
    assert result["A", "Part1"].address == ["A", "Part1"]
