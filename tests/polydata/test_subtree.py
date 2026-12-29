"""
The methods of a block that cascade over its subtree (sections 3.7 and 3.9 of the
data model proposal), checked on the mesh of section 3.16: two H8 cells and seven
L2 beams that share one point cloud.
"""

import numpy as np
import pytest

from sigmaepsilon.math.linalg.sparse import JaggedArray
from sigmaepsilon.mesh import CartesianFrame, LineData, PointData, PolyData
from sigmaepsilon.mesh.cells import H8, L2, T3
from sigmaepsilon.mesh.data.cascade import cascade
from sigmaepsilon.mesh.grid import grid
from sigmaepsilon.mesh.topoarray import TopologyArray


def _edges(topo: np.ndarray) -> np.ndarray:
    bottom = [(0, 1), (1, 2), (2, 3), (3, 0)]
    edges = np.vstack([topo[:, [i, j]] for i, j in bottom])
    return np.unique(np.sort(edges, axis=1), axis=0)


@pytest.fixture
def mesh() -> PolyData:
    coords, topo = grid(size=(2, 1, 1), shape=(2, 1, 1), eshape="H8")
    frame = CartesianFrame(dim=3)
    mesh = PolyData(pointdata=PointData(x=coords, frame=frame))
    mesh["Structure"] = PolyData()
    mesh["Structure"]["Solids"] = PolyData(celldata=H8(topology=topo))
    mesh["Structure"]["Beams"] = LineData(celldata=L2(topology=_edges(topo), A=0.01))
    return mesh


def test_a_block_without_cells_answers_for_its_subtree(mesh: PolyData):
    s = mesh["Structure"]

    assert s.celldata is None
    assert np.array_equal(s.id, np.arange(9))
    topology = s.topology()
    assert isinstance(topology, TopologyArray)
    assert list(topology.widths()) == [8, 8] + [2] * 7
    assert s.celltypes().tolist() == ["H8"] * 2 + ["L2"] * 7
    assert s.volumes().shape == (9,)
    assert s.number_of_cells() == 9
    assert s["Solids"].topology().to_numpy().shape == (2, 8)


def test_the_reductions_add_up(mesh: PolyData):
    s = mesh["Structure"]
    solids, beams = s["Solids"].celldata, s["Beams"].celldata

    assert s["Solids"].volume() == pytest.approx(2.0)
    assert s["Solids"].volume() == pytest.approx(solids.volumes().sum())
    assert s.volume() == pytest.approx(sum(b.volume() for b in s.values()))
    assert mesh.volume() == pytest.approx(s.volume())
    assert s["Beams"].volume() == pytest.approx(0.07)
    assert s.volume() == pytest.approx(2.07)
    assert np.allclose(s.volumes()[:2], [1.0, 1.0])
    lengths = s.lengths()
    assert np.all(np.isnan(lengths[:2])) and np.allclose(lengths[2:], 1.0)
    assert s.length() == pytest.approx(7.0)
    assert s.length() == pytest.approx(s["Beams"].length())
    assert s.number_of_cells() == sum(b.number_of_cells() for b in s.values())
    assert (s.id[s.celltypes() == "L2"] == beams.id).all()


def test_a_block_without_cross_section_raises(mesh: PolyData):
    s = mesh["Structure"]
    coords, topo = grid(size=(2, 1, 1), shape=(2, 1, 1), eshape="H8")
    s["Bare"] = LineData(celldata=L2(topology=_edges(topo)))

    assert s.length() == pytest.approx(14.0)
    assert s["Solids"].volume() == pytest.approx(2.0)
    # it counted as 1.0 in 3.8
    with pytest.raises(ValueError, match=r"\['Structure', 'Bare'\].*'A'"):
        s.volume()
    # the configuration gives the fallback, and the cells keep their own
    s.config.attrs.A = 0.5
    assert s.volume() == pytest.approx(2.0 + 0.07 + 7 * 0.5)


def test_volume_inputs_fall_back_to_the_configuration(mesh: PolyData):
    x = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    mesh = PolyData(PointData(x=x))
    mesh["Parts", "Plate"] = PolyData(T3(topology=np.array([[0, 1, 2]])))
    plate = mesh["Parts", "Plate"].celldata
    with pytest.raises(ValueError, match=r"\['Parts', 'Plate'\].*'t'"):
        plate.thickness()
    mesh.config.attrs.t = 0.02
    assert plate.thickness().tolist() == [0.02]
    mesh["Parts"].config.attrs.t = 0.01  # the nearer block wins
    assert plate.thickness().tolist() == [0.01]
    assert plate.volume() == pytest.approx(0.005)
    mesh["Parts", "Plate"].config.attrs.t = 0.04  # the block of the cells
    assert plate.thickness().tolist() == [0.04]
    plate.t = 0.03  # the cells win
    assert plate.thickness().tolist() == [0.03]
    # the weights use the volumes once there is a thickness
    assert plate._weight_volumes_().tolist() == pytest.approx([0.015])


def test_areas_are_nan_where_not_defined():
    x = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    mesh = PolyData(PointData(x=x))
    mesh["Lines"] = PolyData(L2(topology=np.array([[0, 1]]), A=2.0))
    mesh["Faces"] = PolyData(T3(topology=np.array([[0, 1, 2]]), t=1.0))

    areas = mesh.areas()
    assert np.isnan(areas[0]) and areas[1] == pytest.approx(0.5)
    assert mesh.area() == pytest.approx(0.5)


def test_filters_select_the_blocks(mesh: PolyData):
    s = mesh["Structure"]

    assert s.number_of_cells(blocktype=LineData) == 7
    assert s.volumes(blocktype=LineData).shape == (7,)
    assert s.topology(blocktype=LineData).to_numpy().shape == (7, 2)
    assert mesh.number_of_cells(deep=False) == 0


class TestGlobalPointIds:
    @pytest.fixture
    def two_clouds(self) -> PolyData:
        frame = CartesianFrame(dim=3)
        coords, topo = grid(size=(1, 1, 1), shape=(1, 1, 1), eshape="H8")
        mesh = PolyData()
        mesh["A"] = PolyData(PointData(x=coords, frame=frame), H8(topology=topo))
        mesh["B"] = PolyData(PointData(x=coords + 2.0, frame=frame), H8(topology=topo))
        return mesh

    def test_the_topology_indexes_the_points_of_the_root(self, two_clouds):
        topology = two_clouds.topology().to_numpy()
        stored = two_clouds["B"].celldata.connectivity

        assert np.array_equal(topology[0], two_clouds["A"].celldata.connectivity[0])
        assert np.array_equal(topology[1], stored[0] + 8)
        coords = two_clouds.coords()
        assert np.allclose(coords[topology[1]], two_clouds["B"].celldata.coords()[0])
        assert np.array_equal(two_clouds["B"].topology().to_numpy(), stored + 8)

    def test_the_stored_topology_is_untouched(self, two_clouds):
        stored = two_clouds["B"].celldata.connectivity.copy()
        two_clouds.topology()
        assert np.array_equal(two_clouds["B"].celldata.connectivity, stored)
        assert stored.max() == 7

    def test_cell_coordinates_and_centers_span_the_clouds(self, two_clouds):
        centers = two_clouds.centers()
        assert np.allclose(centers, [[0.5, 0.5, 0.5], [2.5, 2.5, 2.5]])
        assert two_clouds.cells_coords().shape == (2, 8, 3)


class TestCellField:
    @pytest.fixture
    def mesh(self) -> PolyData:
        x = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0]])
        mesh = PolyData(PointData(x=x))
        mesh["L"] = PolyData(L2(topology=np.array([[0, 1], [1, 2]]), A=1.0))
        mesh["T"] = PolyData(T3(topology=np.array([[0, 1, 3]]), t=1.0))
        mesh["L"].celldata["load"] = np.array([1.0, 2.0])
        return mesh

    def test_missing_raises_naming_the_block(self, mesh):
        with pytest.raises(KeyError, match=r"\['T'\]"):
            mesh.cell_field("load")

    def test_missing_fills(self, mesh):
        values = mesh.cell_field("load", missing="fill")
        assert values[:2].tolist() == [1.0, 2.0] and np.isnan(values[2])
        assert mesh.cell_field("load", missing="fill", fill_value=0.0)[2] == 0.0
        assert mesh["L"].cell_field("load").tolist() == [1.0, 2.0]

    def test_an_integer_field_needs_a_fill_value(self, mesh):
        mesh["L"].celldata["group"] = np.array([1, 2])
        with pytest.raises(ValueError, match="fill_value"):
            mesh.cell_field("group", missing="fill")
        with pytest.raises(ValueError, match="cast"):
            mesh.cell_field("group", missing="fill", fill_value=0.5)
        values = mesh.cell_field("group", missing="fill", fill_value=-1)
        assert values.tolist() == [1, 2, -1]

    def test_the_blocks_must_agree_on_the_spec(self, mesh):
        mesh["T"].celldata["load"] = np.array([[1.0, 2.0]])
        with pytest.raises(ValueError, match="agree"):
            mesh.cell_field("load")

    def test_node_values_over_cell_types_are_ragged(self, mesh):
        mesh["L"].celldata.data.set("w", np.ones((2, 2)), location="node")
        mesh["T"].celldata.data.set("w", np.zeros((1, 3)), location="node")
        values = mesh.cell_field("w")
        assert isinstance(values, JaggedArray)
        assert list(values.widths()) == [2, 2, 3]
        filled = mesh.cell_field("w", missing="fill", blocktype=PolyData)
        assert list(filled.widths()) == [2, 2, 3]
        del mesh["T"].celldata.data["w"]
        filled = mesh.cell_field("w", missing="fill")
        assert list(filled.widths()) == [2, 2, 3]
        assert np.all(np.isnan(filled.flatten()[4:]))

    def test_core_fields_and_ids(self, mesh):
        assert mesh.cell_field("A", missing="fill").shape == (3,)
        assert np.array_equal(mesh.cell_field("id"), mesh.id)
        with pytest.raises(KeyError):
            mesh.cell_field("nothing", missing="fill")
        with pytest.raises(ValueError):
            mesh.cell_field("load", missing="ignore")


class TestCaching:
    def test_ids_before_and_after_lock_agree(self, mesh: PolyData):
        before = mesh.id, mesh.pointdata.id, mesh["Structure"]["Beams"].celldata.id
        mesh.lock()
        after = mesh.id, mesh.pointdata.id, mesh["Structure"]["Beams"].celldata.id
        assert all(np.array_equal(a, b) for a, b in zip(before, after))
        mesh.unlock()

    def test_results_are_cached_while_locked(self, mesh: PolyData):
        s = mesh["Structure"]
        mesh.lock()
        first = s.volumes()
        first[:] = -1.0  # a copy: the cache is not changed
        assert np.allclose(s.volumes()[:2], 1.0)
        assert len(mesh._cache_) > 0
        mesh.unlock()
        assert mesh._cache_ == {}

    def test_writing_a_field_drops_the_cache(self, mesh: PolyData):
        s = mesh["Structure"]
        mesh.lock()
        assert s["Beams"].volume() == pytest.approx(0.07)
        s["Beams"].celldata.A = 0.02
        assert s["Beams"].volume() == pytest.approx(0.14)
        mesh.pointdata.x = mesh.pointdata.x * 2.0
        assert s["Solids"].volume() == pytest.approx(16.0)
        mesh.unlock()

    def test_moving_a_block_gives_new_ids_and_keeps_its_arrays(self, mesh: PolyData):
        s = mesh["Structure"]
        beams = s["Beams"]
        stored = beams.celldata._store.keys()
        connectivity = beams.celldata.connectivity
        del s["Beams"]
        mesh["Other"] = beams
        mesh.lock()
        assert np.array_equal(beams.celldata.id, np.arange(2, 9))
        assert np.array_equal(mesh.id, np.arange(9))
        assert beams.celldata._store.keys() == stored
        assert beams.celldata.connectivity is connectivity
        mesh.unlock()


def test_a_package_registers_its_own_cascading_method(mesh: PolyData):
    class Counted(PolyData):
        label = "TestSubtreeCounted"

        @cascade(reduce="concat")
        def nodes_per_cell(self) -> np.ndarray:
            return np.full(len(self.celldata), self.celldata.connectivity.shape[1])

    tree = Counted(mesh.pointdata.copy() if hasattr(mesh.pointdata, "copy") else None)
    assert Counted.nodes_per_cell.__cascade__ == "concat"
    with pytest.raises(ValueError):
        cascade(reduce="mean")
    assert tree.nodes_per_cell().shape == (0,)


def test_a_view_of_the_cells_of_a_block_has_their_ids(mesh: PolyData):
    from copy import copy

    beams = mesh["Structure"]["Beams"]
    view = copy(beams.celldata)
    assert view.id is None  # a copy is outside of the mesh
    view._container = beams  # a package's view of the cells, e.g. fem's shells
    assert np.array_equal(view.id, beams.celldata.id)


class TestEdges:
    """The corners of the walk: empty meshes, unhashable arguments, old files."""

    def test_an_empty_mesh_has_empty_coordinates_and_topology(self):
        empty = PolyData(PointData(x=np.zeros((3, 3))))
        assert empty.cells_coords().shape == (0, 0)
        assert empty.topology().to_numpy().shape == (0, 0)

    def test_cells_without_points_keep_their_topology(self):
        topo = np.array([[0, 1, 2], [1, 2, 3]])
        mesh = PolyData(T3(topology=topo, t=1.0))
        assert np.array_equal(mesh.topology().to_numpy(), topo)

    def test_unhashable_arguments_are_not_cached(self):
        class ScaledMesh(PolyData):
            label = "SubtreeTestScaledMesh"

            @cascade(reduce="concat")
            def scaled_ids(self, factors: list) -> np.ndarray:
                return self.celldata.id * factors[0]

        x = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]])
        mesh = ScaledMesh(PointData(x=x))
        mesh["A"] = ScaledMesh(L2(topology=np.array([[0, 1], [1, 2]]), A=1.0))
        mesh.lock()
        assert mesh.scaled_ids([2]).tolist() == [0, 2]
        assert mesh.scaled_ids([3]).tolist() == [0, 3]
        assert not any(k[0].endswith("scaled_ids") for k in mesh._cache_)

    def test_missing_thickness_of_cells_outside_of_a_mesh(self):
        cells = T3(topology=np.array([[0, 1, 2]]))
        with pytest.raises(ValueError, match="a block outside of a mesh"):
            cells.thickness()

    def test_a_view_of_another_length_has_no_ids(self, mesh: PolyData):
        from copy import copy

        beams = mesh["Structure"]["Beams"]
        view = L2(topology=beams.celldata.connectivity[:2], A=0.01)
        view._container = beams
        assert view.id is None
        assert copy(beams.celldata).id is None

    def test_ids_stored_before_3_8_are_dropped_on_load(self):
        cells = L2(topology=np.array([[0, 1]]), A=1.0)
        cells._store.write("id", np.array([7]), core=True)  # as 3.7 stored it
        state = dict(cells.__getstate__())
        state.pop("_id_set_", None)
        restored = L2.__new__(L2)
        restored.__setstate__(state)
        assert not restored._store.has_value("id", True)


class TestIndexManagers:
    def test_pim_and_cim_hand_out_ids_after_the_mesh(self, mesh: PolyData):
        with pytest.warns(DeprecationWarning, match="PolyData.pim"):
            assert mesh.pim.generate() == 12
        with pytest.warns(DeprecationWarning, match="PolyData.cim"):
            assert mesh.cim.generate() == 9

    def test_pim_and_cim_are_none_below_the_root(self, mesh: PolyData):
        with pytest.warns(DeprecationWarning):
            assert mesh["Structure"].pim is None
        with pytest.warns(DeprecationWarning):
            assert mesh["Structure"].cim is None
