"""
Section 2.9 of the data model proposal: methods on a subtree don't line up.

On a block holding two H8 cells and seven L2 cells, these tests pinned the walks of
3.7, each with its own rules. P5 gave the methods one walk (section 3.9), so they
now assert that the results line up.
"""

import numpy as np
import pytest

from sigmaepsilon.mesh import PolyData
from sigmaepsilon.mesh.topoarray import TopologyArray

pytestmark = pytest.mark.audit("2.9")


def test_per_cell_results_have_a_row_for_every_cell(mixed_mesh: PolyData):
    assert len(mixed_mesh.id) == 9
    with pytest.raises(ValueError, match="'A'"):  # the beams have no `A`
        mixed_mesh.volumes()
    mixed_mesh.config.attrs.A = 0.01
    assert len(mixed_mesh.volumes()) == 9
    areas = mixed_mesh.areas()
    assert len(areas) == 9
    # neither the H8 nor the L2 cells have a surface area
    assert np.all(np.isnan(areas))
    assert mixed_mesh.area() == 0.0


def test_ragged_topology_gives_ragged_cell_coordinates(mixed_mesh: PolyData):
    topology = mixed_mesh.topology()

    assert isinstance(topology, TopologyArray)
    assert sorted(set(topology.widths())) == [2, 8]
    coords = mixed_mesh.cells_coords()
    assert list(coords.widths()) == [8, 8] + [2] * 7
    assert np.allclose(coords.flatten(), mixed_mesh.coords()[topology.flatten()])


def test_volume_raises_for_beams_without_cross_section(mixed_mesh: PolyData):
    assert mixed_mesh["Solids"].volume() == pytest.approx(2.0)
    with pytest.raises(ValueError, match=r"\['Beams'\].*'A'"):
        mixed_mesh["Beams"].volume()
    mixed_mesh["Beams"].celldata.A = 0.01
    assert mixed_mesh.volume() == pytest.approx(2.07)


def test_a_subtree_has_the_ids_of_its_cells(mixed_mesh: PolyData):
    assert np.all(mixed_mesh.id == np.arange(9))
    assert np.all(mixed_mesh["Beams"].id == np.arange(2, 9))
    assert np.all(mixed_mesh["Beams"].celldata.id == np.arange(2, 9))
