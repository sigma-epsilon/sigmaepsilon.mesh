"""
Section 2.5 of the data model proposal: block metadata and configuration live
in ad hoc places.

The tests of the items of a block pin the behaviour of 3.8, which P6.6 changes.
The tests of the configuration assert the behaviour of the block configuration of
P6.2 and P6.3, which replaces the `DeepDict` of 3.x. The bug of ``pvplot`` removing
the stored colour was fixed by P1.6.
"""

import numpy as np
import pytest

from sigmaepsilon.mesh import PolyData, LineData, PointData, CartesianFrame
from sigmaepsilon.mesh.cells import L2

from .conftest import BEAM_TOPOLOGY

pytestmark = pytest.mark.audit("2.5")



def test_metadata_sits_in_the_dict_of_child_blocks(mixed_mesh: PolyData):
    with pytest.warns(FutureWarning, match="items of a PolyData are blocks only"):
        mixed_mesh["Solids"]["material"] = "steel"

    assert mixed_mesh["Solids"]["material"] == "steel"
    assert list(mixed_mesh["Solids"].keys()) == ["material"]


def test_reading_a_typo_creates_an_empty_child_block(mixed_mesh: PolyData):
    with pytest.warns(FutureWarning, match="from 4.0 on it raises a KeyError"):
        _ = mixed_mesh["Solids"]["materal"]

    assert list(mixed_mesh["Solids"].keys()) == ["materal"]
    assert isinstance(mixed_mesh["Solids"]["materal"], PolyData)


def test_class_defaults_are_not_written_into_instances(mixed_mesh: PolyData):
    assert mixed_mesh.config.local_values() == {}
    assert mixed_mesh["Solids"].config.local_values() == {}
    assert mixed_mesh["Solids"].resolved_style().show_edges is True


def test_value_set_on_parent_reaches_children(mixed_mesh: PolyData):
    mixed_mesh.config.style.color = "red"

    assert mixed_mesh["Solids"].resolved_style().color == "red"
    assert mixed_mesh["Beams"].resolved_style().color == "red"


def test_lookup_merges_single_properties(mixed_mesh: PolyData):
    mixed_mesh.config.style.opacity = 0.5
    mixed_mesh["Solids"].config.style.color = "blue"

    resolved = mixed_mesh["Solids"].resolved_style()

    assert resolved.opacity == 0.5
    assert resolved.color == "blue"


def test_linedata_defaults_are_presets():
    frame = CartesianFrame(dim=3)
    coords = np.zeros((11, 3))
    lines = LineData(
        PointData(x=coords, frame=frame), L2(topology=BEAM_TOPOLOGY, frames=frame)
    )

    assert lines.config.local_values() == {}
    resolved = lines.resolved_style("pyvista")
    assert (resolved.color, resolved.line_width, resolved.tube) == ("k", 10.0, True)


def test_plotting_with_scalars_keeps_the_stored_colour(mixed_mesh: PolyData):
    pytest.importorskip("pyvista")
    block = mixed_mesh["Beams"]
    block.config.style.color = "red"
    scalars = np.arange(len(mixed_mesh.pointdata), dtype=float)

    mixed_mesh.pvplot(
        notebook=False, scalars=scalars, return_plotter=True, off_screen=True
    )

    assert block.config.style.color == "red"
    assert block.config.local_values() == {"style": {"color": "red"}}
