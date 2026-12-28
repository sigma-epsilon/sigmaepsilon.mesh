"""
Round trips of meshes and their data through ``pickle`` and ``deepcopy``.
"""

import copy
import pickle

import numpy as np
import pytest

from sigmaepsilon.mesh import (
    CartesianFrame,
    LineData,
    PointData,
    PolyData,
    TriMesh,
    triangulate,
)
from sigmaepsilon.mesh.cells import H8, L2, T3
from sigmaepsilon.mesh.data.akwrapper import AkWrapper
from sigmaepsilon.mesh.grid import grid

ROUND_TRIPS = {
    "deepcopy": copy.deepcopy,
    **{
        f"pickle-{protocol}": (
            lambda obj, protocol=protocol: pickle.loads(pickle.dumps(obj, protocol))
        )
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1)
    },
}


@pytest.fixture(params=ROUND_TRIPS.values(), ids=ROUND_TRIPS.keys())
def round_trip(request):
    return request.param


@pytest.fixture
def mesh() -> PolyData:
    """
    A nested mesh with point data, cell data, frames and user fields, where one
    of the blocks has its own points and the blocks are of different types.
    """
    frame = CartesianFrame(dim=3).orient_new("Space", [0, 0, np.pi / 6], "XYZ")
    frame._origo = np.array([1.0, 2.0, 3.0])
    coords, topology = grid(size=(2, 1, 1), shape=(2, 1, 1), eshape="H8")

    pd = PointData(x=coords, frame=frame)
    pd["temperature"] = np.arange(12, dtype=float)
    pd.activity = np.arange(12) % 2 == 0
    mesh = PolyData(pd)

    solids = H8(topology=topology, frames=frame)
    solids["density"] = np.array([1.0, 2.0])
    mesh["parts", "solids"] = PolyData(solids)

    beams = L2(topology=np.array([[0, 4], [4, 8], [2, 6]]), A=np.array([1.0, 2.0, 3.0]))
    mesh["parts", "beams"] = LineData(beams)
    mesh["parts", "beams"].config.style.color = "red"
    mesh["parts"].config.attrs.t = 0.01

    x, triangles, _ = triangulate(size=(8, 6), shape=(3, 3))
    mesh["plate"] = TriMesh(
        PointData(x=x, frame=CartesianFrame(dim=3)), T3(topology=triangles, t=0.5)
    )
    mesh["parts"].config.attrs.supplier = {"name": "steel"}
    mesh.name = "structure"
    return mesh


def assert_same_fields(a, b, ids: bool = True):
    """
    The fields of `a` and `b` are the same. With `ids=False`, `b` is out of the mesh
    of `a` and has no ids, which are computed from the place in a mesh.
    """
    assert list(a.core) == list(b.core)
    assert list(a.data) == list(b.data)
    fields = a.fields if ids else [f for f in a.fields if f != "id"]
    assert fields == b.fields
    if not ids:
        assert not b.has_id and b.id is None
    for field in fields:
        x, y = a.to_numpy(field), b.to_numpy(field)
        # fields filled up by `to_standard_form` have NaN values
        assert np.array_equal(x, y, equal_nan=x.dtype.kind == "f")


def assert_same_mesh(a: PolyData, b: PolyData):
    blocks_a = list(a.blocks(inclusive=True))
    blocks_b = list(b.blocks(inclusive=True))
    assert len(blocks_a) == len(blocks_b)

    for x, y in zip(blocks_a, blocks_b):
        assert type(x) is type(y)
        assert list(x.keys()) == list(y.keys())
        assert x.address == y.address
        assert x.celltype is y.celltype
        assert x.config == y.config
        assert x.config.local_values() == y.config.local_values()

        assert (x.pointdata is None) == (y.pointdata is None)
        if x.pointdata is not None:
            assert type(x.pointdata) is type(y.pointdata)
            assert_same_fields(x.pointdata, y.pointdata)
            assert type(x.pointdata.frame) is type(y.pointdata.frame)
            assert np.array_equal(x.pointdata.frame.axes, y.pointdata.frame.axes)
            assert np.array_equal(x.pointdata.frame.origo, y.pointdata.frame.origo)

        assert (x.celldata is None) == (y.celldata is None)
        if x.celldata is not None:
            assert type(x.celldata) is type(y.celldata)
            assert_same_fields(x.celldata, y.celldata)


def test_mesh(mesh: PolyData, round_trip):
    result = round_trip(mesh)

    assert result is not mesh
    assert_same_mesh(mesh, result)
    assert result.name == "structure"
    assert result["parts"].config.attrs.supplier == {"name": "steel"}


def test_links_point_into_the_copy(mesh: PolyData, round_trip):
    result = round_trip(mesh)

    assert result.is_root()
    for block in result.blocks(inclusive=True):
        assert block.root is result
        if block.pointdata is not None:
            assert block.pointdata.container is block
        if block.celldata is not None:
            assert block.celldata.container is block
            assert block.celldata.pointdata is block.source().pointdata


def test_copy_is_independent(mesh: PolyData, round_trip):
    result = round_trip(mesh)
    x = mesh.pointdata.x.copy()
    axes = np.array(mesh.pointdata.frame.axes)

    result.pointdata["temperature"] = np.zeros(12)
    result["parts", "solids"].celldata["density"] = np.zeros(2)
    result["parts"].config.attrs.supplier["name"] = "timber"
    result["parts", "beams"].config.style.color = "blue"
    del result["plate"]
    with pytest.warns(DeprecationWarning, match="removed in 4.0"):
        result.rotate("Space", [0, 0, 1.0], "XYZ")

    assert not np.allclose(result.pointdata.x, x)
    assert np.array_equal(mesh.pointdata.x, x)
    assert np.array_equal(mesh.pointdata.frame.axes, axes)
    assert np.array_equal(mesh.pointdata["temperature"], np.arange(12))
    assert np.array_equal(mesh["parts", "solids"].celldata["density"], [1, 2])
    assert mesh["parts"].config.attrs.supplier == {"name": "steel"}
    assert mesh["parts", "beams"].config.style.color == "red"
    assert "plate" in mesh


def test_copy_can_be_edited(mesh: PolyData, round_trip):
    result = round_trip(mesh)
    n_points = sum(len(b.pointdata) for b in result.pointblocks(inclusive=True))
    n_cells = result.number_of_cells()
    x, triangles, _ = triangulate(size=(1, 1), shape=(2, 2))

    result["new"] = TriMesh(PointData(x=x), T3(topology=triangles))

    assert np.array_equal(result["new"].pointdata.id, n_points + np.arange(len(x)))
    assert np.array_equal(
        result["new"].celldata.id, n_cells + np.arange(len(triangles))
    )
    assert result.pointdata.x.flags.writeable == mesh.pointdata.x.flags.writeable


def test_methods_of_the_copy(mesh: PolyData, round_trip):
    result = round_trip(mesh)

    assert result["plate"].area() == pytest.approx(48.0)
    assert np.allclose(result.volumes(), mesh.volumes())
    assert np.allclose(result.coords(), mesh.coords())


def test_block_becomes_the_root_of_a_new_mesh(mesh: PolyData, round_trip):
    result = round_trip(mesh["parts"])

    assert result.is_root() and result.key is None
    assert list(result.keys()) == ["solids", "beams"]
    assert np.array_equal(result["solids"].celldata.id, [0, 1])
    assert np.array_equal(result["beams"].celldata.id, [2, 3, 4])
    assert result.number_of_cells() == 5
    # the points of the mesh are still available through the cells
    assert np.array_equal(result["solids"].celldata.pointdata.x, mesh.pointdata.x)
    # the original is left alone
    assert np.array_equal(mesh["parts", "solids"].celldata.id, [0, 1])
    assert mesh["parts"].parent is mesh


def test_block_without_point_data_shortcut(mesh: PolyData, round_trip):
    # `to_standard_form` clears the reference of the cells to the points
    mesh.to_standard_form()
    result = round_trip(mesh)

    assert_same_mesh(mesh, result)
    assert result["plate"].source() is result


def test_ids_set_by_the_user_are_kept(mesh: PolyData, round_trip):
    with pytest.warns(DeprecationWarning, match="it is removed in 4.0"):
        mesh.pointdata.id = np.arange(100, 112)

    assert np.array_equal(round_trip(mesh).pointdata.id, np.arange(100, 112))


def test_copy_of_a_locked_mesh_is_not_locked(mesh: PolyData, round_trip):
    mesh.lock(create_mappers=True)
    result = round_trip(mesh)

    assert mesh.locked
    assert not result.locked
    # the mappers refer to the blocks of the original, they are generated again
    result.lock(create_mappers=True)
    assert result.blocks_of_cells(0)[0] is result["parts", "solids"]


def test_point_data(mesh: PolyData, round_trip):
    result = round_trip(mesh.pointdata)

    assert type(result) is PointData
    assert result.container is None
    assert_same_fields(mesh.pointdata, result, ids=False)
    assert np.array_equal(result.frame.axes, mesh.pointdata.frame.axes)
    assert np.array_equal(result.frame.origo, [1.0, 2.0, 3.0])


def test_point_data_without_frame(round_trip):
    pd = PointData(np.zeros((4, 3)))

    assert np.array_equal(round_trip(pd).frame.axes, np.eye(3))


def test_cells(mesh: PolyData, round_trip):
    cells = mesh["parts", "solids"].celldata
    result = round_trip(cells)

    assert type(result) is H8
    assert result.container is None
    assert_same_fields(cells, result, ids=False)
    assert np.array_equal(result.pointdata.x, mesh.pointdata.x)
    assert result.volume() == pytest.approx(cells.volume())


def test_wrapper(round_trip):
    with pytest.warns(DeprecationWarning, match="AkWrapper"):
        wrapper = AkWrapper(fields={"a": np.arange(3)})

    assert type(round_trip(wrapper)) is AkWrapper
    assert_same_fields(wrapper, round_trip(wrapper))


def test_additional_attributes(mesh: PolyData, round_trip):
    mesh.note = ["a"]
    # attributes that store no data warn, and raise from 4.0
    with pytest.warns(FutureWarning, match="undeclared attribute"):
        mesh.pointdata.note = ["b"]
    with pytest.warns(FutureWarning, match="undeclared attribute"):
        mesh["plate"].celldata.note = ["c"]
    result = round_trip(mesh)

    assert result.note == ["a"] and result.note is not mesh.note
    assert result.pointdata.note == ["b"]
    assert result["plate"].celldata.note == ["c"]


def test_shallow_copy_shares_the_data(mesh: PolyData):
    keys = list(mesh.keys())
    result = mesh.copy()

    assert list(result.keys()) == keys
    assert result.pointdata is mesh.pointdata
    assert result["plate"].celldata is mesh["plate"].celldata
    assert result["parts"].config.attrs.supplier == {"name": "steel"}


def test_items_of_3x_that_are_not_blocks_are_left_out(mesh: PolyData):
    dict.__setitem__(mesh["parts"], "note", 5)  # as a pickle of 3.x has it
    data = pickle.dumps(mesh)
    with pytest.warns(UserWarning, match=r"The items \['note'\] of a pickled"):
        result = pickle.loads(data)
    assert list(result["parts"].keys()) == ["solids", "beams"]
