"""
Frames of points and cells (§3.3 of design/data-model-proposal.md, P4 of the
implementation plan): the three storage forms, read-only frames fixed after
construction, and the kernels that read the stored forms.
"""

import copy
import pickle

import numpy as np
import pytest
from sigmaepsilon.math.linalg import ReferenceFrame

from sigmaepsilon.mesh import CartesianFrame, PointData, PolyData
from sigmaepsilon.mesh.cells import H8, L2, Q4, T3
from sigmaepsilon.mesh.data.frames import FrameStorage
from sigmaepsilon.mesh.grid import grid
from sigmaepsilon.mesh.utils.utils import points_of_cells

AXES3 = np.stack([np.eye(3), np.eye(3)[[1, 2, 0]], np.eye(3)[[2, 0, 1]]])


def _beams(n: int, **kwargs) -> PolyData:
    """`n` beams on a straight line along global X."""
    x = np.zeros((n + 1, 3))
    x[:, 0] = np.arange(n + 1, dtype=float)
    topology = np.stack([np.arange(n), np.arange(1, n + 1)], axis=1)
    return PolyData(PointData(x=x), L2(topology=topology, **kwargs))


def _solids() -> PolyData:
    coords, topology = grid(size=(1, 1, 1), shape=(2, 2, 2), eshape="H8")
    frame = CartesianFrame(dim=3)
    return PolyData(PointData(x=coords, frame=frame), H8(topology=topology))


# ------------------------------------------------------------------ storage


def test_forms_of_the_storage():
    shared = FrameStorage(np.eye(3), 5)
    per_cell = FrameStorage(np.tile(np.eye(3), (5, 1, 1)), 5)
    indexed = FrameStorage(AXES3, 5, index=[0, 1, 2, 0, 1])

    assert [s.form for s in (shared, per_cell, indexed)] == [
        "shared",
        "per_cell",
        "indexed",
    ]
    assert shared.nbytes == 72
    assert per_cell.nbytes == 5 * 72
    assert indexed.nbytes == 3 * 72 + 5 * 8
    assert all(len(s) == s.n_items == 5 for s in (shared, per_cell, indexed))
    assert shared.dim == 3 and indexed.index.tolist() == [0, 1, 2, 0, 1]
    assert shared.index is None
    assert "indexed" in repr(indexed)
    # a single frame stacked as (1, d, d) is shared
    assert FrameStorage(np.eye(3)[None], 5).form == "shared"


def test_expanded_frames_are_read_only_views():
    axes = np.tile(np.eye(3), (4, 1, 1))
    shared, per_cell = FrameStorage(np.eye(3), 4), FrameStorage(axes, 4)
    indexed = FrameStorage(AXES3, 4, index=[2, 1, 0, 2])

    for storage in (shared, per_cell, indexed):
        frames = storage.expand()
        assert frames.shape == (4, 3, 3)
        assert not frames.flags.writeable
        with pytest.raises(ValueError):
            frames[0, 0, 0] = 2.0
    assert np.shares_memory(shared.expand(), shared.axes)
    assert np.shares_memory(per_cell.expand(), per_cell.axes)
    assert np.array_equal(indexed.expand()[0], AXES3[2])
    # the given array is copied
    axes[0, 0, 0] = 5.0
    assert per_cell.axes[0, 0, 0] == 1.0


def test_axis_of_every_cell():
    indexed = FrameStorage(AXES3, 4, index=[2, 1, 0, 2])
    for storage in (indexed, FrameStorage(indexed.expand(), 4)):
        assert np.array_equal(storage.axis(2), indexed.expand()[:, 2, :])
    assert np.array_equal(FrameStorage(np.eye(3), 4).axis(0), np.tile([1, 0, 0], (4, 1)))


def test_take_keeps_the_form():
    shared = FrameStorage(np.eye(3), 5)
    per_cell = FrameStorage(np.arange(45.0).reshape(5, 3, 3), 5)
    indexed = FrameStorage(AXES3, 5, index=[0, 1, 2, 0, 1])

    for storage in (shared, per_cell, indexed):
        part = storage.take([1, 3])
        assert part.form == storage.form and len(part) == 2
        assert np.array_equal(part.expand(), storage.expand()[[1, 3]])
    assert np.array_equal(indexed.take(np.array([True, False] * 2 + [True])).index, [0, 2, 1])


@pytest.mark.parametrize(
    "args, kwargs, error",
    [
        ((np.eye(3), -1), {}, ValueError),
        ((np.zeros(3), 2), {}, ValueError),
        ((np.zeros((2, 3, 2)), 2), {}, ValueError),
        ((np.full((3, 3), np.nan), 2), {}, ValueError),
        ((np.tile(np.eye(3), (3, 1, 1)), 2), {}, ValueError),
        ((AXES3, 2), {"index": [0, 1, 2]}, ValueError),
        ((AXES3, 2), {"index": [[0, 1]]}, ValueError),
        ((AXES3, 2), {"index": [0.0, 1.0]}, TypeError),
        ((AXES3, 2), {"index": [0, 3]}, ValueError),
        ((AXES3, 2), {"index": [-1, 0]}, ValueError),
    ],
)
def test_invalid_storage(args, kwargs, error):
    with pytest.raises(error):
        FrameStorage(*args, **kwargs)


def test_storage_from_values():
    storage = FrameStorage(np.eye(3), 2)
    assert FrameStorage.from_value(storage, 2) is storage
    assert FrameStorage.from_value(CartesianFrame(dim=3), 2).form == "shared"
    assert FrameStorage.from_value(np.eye(3)[None], 2, index=[0, 0]).form == "indexed"
    with pytest.raises(ValueError):
        FrameStorage.from_value(storage, 3)
    with pytest.raises(TypeError):
        FrameStorage.from_value(storage, 2, index=[0, 0])
    with pytest.raises(TypeError):
        FrameStorage.from_value([[1.0, 0.0], [0.0, 1.0]], 2)


def test_storage_round_trips():
    indexed = FrameStorage(AXES3, 4, index=[2, 1, 0, 2])
    result = pickle.loads(pickle.dumps(indexed))
    assert result.form == "indexed"
    assert np.array_equal(result.expand(), indexed.expand())
    assert not result.axes.flags.writeable and not result.index.flags.writeable
    assert copy.deepcopy(indexed) is indexed  # immutable, shared
    shared = pickle.loads(pickle.dumps(FrameStorage(np.eye(3), 2)))
    assert shared.form == "shared" and shared.index is None


# -------------------------------------------------------------------- cells


def test_block_without_frames_shares_the_frame_of_its_points():
    mesh = _solids()
    cells = mesh.celldata

    assert not cells.has_frames
    frames = cells.frames
    assert cells.has_frames and cells._frames_.form == "shared"
    assert cells._frames_.nbytes == 72
    assert np.array_equal(frames, np.tile(np.eye(3), (len(cells), 1, 1)))


def test_lines_and_surfaces_compute_frames_of_their_own():
    mesh = _beams(3)
    assert mesh.celldata._frame_storage_().form == "per_cell"
    assert np.allclose(mesh.celldata.frames[:, 0, :], [1.0, 0.0, 0.0])

    coords, topology = grid(size=(1, 1), shape=(2, 2), eshape="Q4")
    plate = PolyData(PointData(x=coords), Q4(topology=topology))
    assert np.allclose(plate.celldata.normals(), [0.0, 0.0, 1.0])


def test_frames_are_read_only():
    cells = _beams(3, frames=CartesianFrame(dim=3)).celldata
    with pytest.raises(ValueError):
        cells.frames[0, 0, 0] = 2.0
    # a frame object over them is independent of the block
    frame = ReferenceFrame(cells.frames)
    frame.axes = np.zeros((3, 3, 3))
    assert np.array_equal(cells.frames[0], np.eye(3))


def test_setting_frames_after_construction_is_deprecated():
    cells = _beams(3).celldata
    with pytest.warns(DeprecationWarning, match="it is removed in 4.0"):
        cells.frames = AXES3
    assert np.array_equal(cells.frames, AXES3)
    assert cells._frames_.form == "per_cell"


def test_frame_index():
    cells = _beams(6, frames=AXES3, frame_index=np.arange(6) % 3).celldata
    assert cells._frames_.form == "indexed"
    assert np.array_equal(cells.frames[4], AXES3[1])
    assert cells.to_numpy("frames").shape == (6, 3, 3)
    with pytest.raises(TypeError, match="needs the 'frames'"):
        L2(topology=np.array([[0, 1]]), frame_index=[0])
    with pytest.raises(TypeError, match="ReferenceFrame"):
        L2(topology=np.array([[0, 1]]), frames=[np.eye(3).tolist()])


def test_indexed_frames_give_the_results_of_expanded_frames():
    # 10^5 beams with 3 orientations (P4 of the plan)
    n = 100_000
    index = np.arange(n) % 3
    indexed = _beams(n, frames=AXES3, frame_index=index).celldata
    expanded = _beams(n, frames=AXES3[index]).celldata

    assert indexed._frames_.nbytes == 3 * 72 + n * 8
    assert expanded._frames_.nbytes == n * 72
    assert np.allclose(indexed.local_coordinates(), expanded.local_coordinates())
    assert np.allclose(indexed.jacobian_matrix(), expanded.jacobian_matrix())
    assert np.allclose(indexed.jacobian(), expanded.jacobian())
    assert np.allclose(indexed.lengths(), expanded.lengths())


def test_triangles_with_shared_and_indexed_frames():
    x = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
    topology = np.array([[0, 1, 2], [1, 3, 2]])
    shared = PolyData(PointData(x=x), T3(topology=topology, frames=np.eye(3)))
    indexed = PolyData(
        PointData(x=x),
        T3(topology=topology, frames=np.eye(3)[None], frame_index=[0, 0]),
    )
    assert np.allclose(shared.celldata.areas(), [0.5, 0.5])
    assert np.allclose(indexed.celldata.areas(), [0.5, 0.5])


def test_points_of_cells_with_the_forms_of_frames():
    x = np.random.default_rng(0).random((5, 3))
    topology = np.array([[0, 1], [1, 2], [2, 3], [3, 4]])
    index = np.array([0, 2, 1, 2])
    reference = points_of_cells(x, topology, local_axes=AXES3[index])

    indexed = points_of_cells(x, topology, local_axes=AXES3, frame_index=index)
    assert np.allclose(indexed, reference)
    broadcast = np.broadcast_to(AXES3[1], (4, 3, 3))
    shared = points_of_cells(x, topology, local_axes=AXES3[1])
    assert np.allclose(points_of_cells(x, topology, local_axes=broadcast), shared)
    assert np.allclose(shared, points_of_cells(x, topology, local_axes=AXES3[[1] * 4]))
    single = points_of_cells(x, topology, local_axes=AXES3[1], frame_index=[0] * 4)
    assert np.allclose(single, shared)


class LegacyFrames(L2):
    """A subclass of 3.6 that computes its frames in the property."""

    label = "L2_LegacyFrames"

    @property
    def frames(self):
        if not self.has_frames:
            self.frames = AXES3[np.arange(len(self)) % 3]
        return super().frames

    @frames.setter
    def frames(self, value):
        super(LegacyFrames, type(self)).frames.__set__(self, value)


class OwnFrames(L2):
    """A cell type that computes its frames in the hook of 3.8."""

    label = "L2_OwnFrames"

    def _default_frames_(self):
        return AXES3[2]


def test_cell_types_that_compute_their_frames():
    x = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]])
    topology = np.array([[0, 1], [1, 2]])
    legacy = PolyData(PointData(x=x), LegacyFrames(topology=topology)).celldata
    with pytest.warns(DeprecationWarning, match="it is removed in 4.0"):
        storage = legacy._frame_storage_()  # the kernels see the frames of the subclass
    assert np.array_equal(storage.expand(), AXES3[:2])

    own = PolyData(PointData(x=x), OwnFrames(topology=topology)).celldata
    assert own._frame_storage_().form == "shared"
    assert np.array_equal(own.frames[1], AXES3[2])


def test_frames_survive_copies_and_pickles():
    mesh = _beams(6, frames=AXES3, frame_index=np.arange(6) % 3)
    for result in (copy.deepcopy(mesh), pickle.loads(pickle.dumps(mesh))):
        assert result.celldata._frames_.form == "indexed"
        assert np.array_equal(result.celldata.frames, mesh.celldata.frames)
    assert copy.copy(mesh.celldata)._frames_ is mesh.celldata._frames_


def test_pickles_of_3_7_with_expanded_frames_load():
    cells = _beams(3).celldata
    state = cells.__getstate__()
    state["_frames_"] = np.tile(np.eye(3), (3, 1, 1))  # as 3.7 pickled it
    result = type(cells).__new__(type(cells))
    result.__setstate__(state)
    assert result._frames_.form == "per_cell"
    assert np.array_equal(result.frames, state["_frames_"])


def test_merged_blocks_get_computed_frames_not_nan():
    mesh = PolyData(_solids().pointdata)
    coords, topology = grid(size=(1, 1, 1), shape=(2, 2, 2), eshape="H8")
    mesh["A"] = PolyData(H8(topology=topology, frames=np.eye(3)))
    mesh["B"] = PolyData(H8(topology=topology))
    mesh.to_standard_form()
    assert np.array_equal(mesh["B"].celldata.frames, np.tile(np.eye(3), (8, 1, 1)))


# ------------------------------------------------------------------- points


def test_points_keep_a_copy_of_their_frame():
    frame = CartesianFrame(dim=3)
    pd = PointData(x=np.zeros((2, 3)), frame=frame)

    frame.orient("Space", [0, 0, np.pi / 2], "XYZ")
    assert np.array_equal(pd.frame.axes, np.eye(3))

    result = pd.frame
    result.orient("Space", [0, 0, np.pi / 2], "XYZ")
    assert np.array_equal(pd.frame.axes, np.eye(3))
    assert pd.frame is not pd.frame
    assert type(pd.frame) is CartesianFrame


# ---------------------------------------------------------------- rotations


@pytest.mark.parametrize("name", ["rotate", "spin"])
def test_rotations_are_deprecated(name):
    mesh = _beams(3, frames=AXES3, frame_index=[0, 1, 2])
    with pytest.warns(DeprecationWarning, match="it is removed in 4.0"):
        getattr(mesh, name)("Space", [0, 0, np.pi / 2], "XYZ")
    storage = mesh.celldata._frames_
    assert storage.form == "indexed"
    assert np.allclose(storage.expand()[0], [[0, 1, 0], [-1, 0, 0], [0, 0, 1]])


def test_rotating_shared_frames_keeps_them_shared():
    mesh = _beams(3, frames=np.eye(3))
    with pytest.warns(DeprecationWarning):
        mesh.celldata._rotate_("Space", [0, 0, np.pi / 2], "XYZ")
    assert mesh.celldata._frames_.form == "shared"
    assert np.allclose(mesh.celldata.frames[2], [[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
