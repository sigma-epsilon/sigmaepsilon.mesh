"""
What version 4.0 removes (P8.1 of ``design/data-model-implementation-plan.md``): the
old names of 3.6, the storage API of 3.6 and the behaviours that warned in 3.8 raise
instead, with a message that names the replacement where there is one.
"""

import subprocess
import sys
import warnings
from importlib import import_module

import numpy as np
import pytest

from sigmaepsilon.mesh import PointData, PolyData
from sigmaepsilon.mesh._deprecation import (
    caller_stacklevel,
    warn_change,
    warn_deprecated,
)
from sigmaepsilon.mesh.cells import H8, L2, Q4
from sigmaepsilon.mesh.data import CellData2d, CellData3d
from sigmaepsilon.mesh.data.registry import celltypes

X = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
TOPOLOGY = np.array([[0, 1, 2, 3]])


@pytest.fixture
def mesh() -> PolyData:
    return PolyData(PointData(x=X), Q4(topology=TOPOLOGY))


# ------------------------------------------------------------------------ names

REMOVED_NAMES = [
    ("typing", "PolyDataLike"),
    ("typing", "PointDataLike"),
    ("typing", "CellDataLike"),
    ("typing", "PolyCellLike"),
    ("typing", "PolyCellProtocol"),
    ("typing", "GeometryProtocol"),
    ("typing", "ABC_PolyCell"),
    ("typing.data", "PolyCellProtocol"),
    ("typing.geometry", "GeometryProtocol"),
    ("data", "PolyCell"),
    ("data.celldata", "PolyDataLike"),
    ("geometry", "PolyCellGeometry1d"),
    ("geometry.geometry", "PolyCellGeometry"),
]

REMOVED_MODULES = [
    "typing.abcakwrapper",
    "typing.abcpolycell",
    "data.polycell",
    "data.akwrapper",
    "data.compat",
    "data._twolayer",
]


@pytest.mark.parametrize("module, name", REMOVED_NAMES)
def test_removed_names(module, name):
    with pytest.raises(AttributeError):
        getattr(import_module(f"sigmaepsilon.mesh.{module}"), name)


@pytest.mark.parametrize("module", REMOVED_MODULES)
def test_removed_modules(module):
    with pytest.raises(ModuleNotFoundError):
        import_module(f"sigmaepsilon.mesh.{module}")


def test_importing_the_package_warns_nothing():
    code = (
        "import warnings; import sigmaepsilon.core; "
        "warnings.simplefilter('error', DeprecationWarning); "
        "warnings.simplefilter('error', FutureWarning); "
        "import sigmaepsilon.mesh, sigmaepsilon.mesh.cells, "
        "sigmaepsilon.mesh.plotting, sigmaepsilon.mesh.recipes"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# --------------------------------------------------------------------- keywords


@pytest.mark.parametrize(
    "build, keyword, replacement",
    [
        (lambda: PointData(coords=X), "coords", "x"),
        (lambda: PointData(x=X, db=None), "db", None),
        (lambda: Q4(topo=TOPOLOGY), "topo", "topology"),
        (lambda: L2(topology=np.array([[0, 1]]), areas=1.0), "areas", "A"),
        (lambda: Q4(topology=TOPOLOGY, i=np.array([0])), "i", None),
        (lambda: Q4(topology=TOPOLOGY, pd=None), "pd", "pointdata"),
        (lambda: Q4(wrap=None), "wrap", None),
        (lambda: PolyData(pd=PointData(x=X)), "pd", "pointdata"),
        (lambda: PolyData(cd=Q4(topology=TOPOLOGY)), "cd", "celldata"),
    ],
)
def test_removed_keywords(build, keyword, replacement):
    with pytest.raises(TypeError, match=rf"\({keyword}=\.\.\.\)` was removed") as e:
        build()
    if replacement is not None:
        assert f"use `{replacement}`" in str(e.value)


def test_ids_are_not_given():
    with pytest.raises(TypeError, match="ids of the points are computed"):
        PointData(x=X, id=np.arange(4))
    with pytest.raises(TypeError, match="ids of the cells are computed"):
        Q4(topology=TOPOLOGY, id=np.array([5]))
    with pytest.raises(AttributeError, match="computed"):
        Q4(topology=TOPOLOGY, fields={"id": np.array([5])})


# ------------------------------------------------------------------- attributes


@pytest.mark.parametrize(
    "path",
    [
        "pd",
        "cd",
        "pim",
        "cim",
        "cell_ids",
        "rotate",
        "spin",
        "celldata.pd",
        "celldata.db",
        "celldata.nodes",
        "celldata.has_nodes",
        "celldata._dbkey_nodes_",
        "celldata._rotate_",
        "pointdata.db",
        "pointdata._dbkey_x_",
        "pointdata._wrapped",
    ],
)
def test_removed_attributes(mesh: PolyData, path: str):
    obj = mesh
    *parents, name = path.split(".")
    for parent in parents:
        obj = getattr(obj, parent)
    with pytest.raises(AttributeError):
        getattr(obj, name)


def test_removed_class_attributes():
    for name in ("_point_class_", "_point_array_class_"):
        assert not hasattr(PolyData, name)
        with pytest.raises(TypeError, match=f"{name}` was removed in 4.0"):
            type("Mesh", (PolyData,), {name: PointData})


def test_ids_and_frames_are_read_only(mesh: PolyData):
    with pytest.raises(AttributeError):
        mesh.pointdata.id = np.arange(4)
    with pytest.raises(AttributeError):
        mesh.celldata.id = np.array([3])
    with pytest.raises(AttributeError):
        mesh.celldata.frames = mesh.celldata.frames
    assert mesh.celldata.id.tolist() == [0]


def test_ids_can_not_be_stored(mesh: PolyData):
    import pickle
    from copy import copy, deepcopy

    cells = mesh.celldata
    for holder in (mesh.pointdata, cells, copy(cells), deepcopy(cells)):
        with pytest.raises(AttributeError, match="'id' is computed"):
            holder.core.set("id", np.arange(len(holder)))
    restored = pickle.loads(pickle.dumps(mesh))
    with pytest.raises(AttributeError, match="'id' is computed"):
        restored.celldata.core.set("id", np.array([3]))
    assert "id" in type(cells).Schema.fields()


# ----------------------------------------------------------------- the storage


def test_fields_are_not_attributes(mesh: PolyData):
    pd = mesh.pointdata
    pd["T"] = np.ones(4)

    with pytest.raises(AttributeError):
        pd.T
    with pytest.raises(AttributeError, match=r"data\['U'\] = value"):
        pd.U = np.ones(4)
    with pytest.raises(AttributeError):
        pd.layout  # an attribute of the Awkward record of 3.6
    assert pd["T"].tolist() == [1.0] * 4


def test_access_by_name_only(mesh: PolyData):
    pd = mesh.pointdata
    with pytest.raises(KeyError):
        pd["__x"]  # the internal name of 3.6
    with pytest.raises(TypeError, match="field names are strings"):
        pd[0]
    assert 0 not in pd
    with pytest.raises(KeyError):
        mesh.pointdata.to_numpy("__x")


def test_internal_names_are_plain_names(mesh: PolyData):
    pd = mesh.pointdata
    pd.data["__x"] = np.ones(4)  # rejected until 4.0
    assert pd.fields == ["x", "id", "__x"]
    assert type(pd["__x"]) is np.ndarray and not hasattr(pd["__x"], "to_numpy")


def test_ragged_fields_are_rejected(mesh: PolyData):
    with pytest.raises((TypeError, ValueError)):
        mesh.pointdata["r"] = [[1.0], [1.0, 2.0], [1.0], [2.0]]


def test_cell_fields_are_pulled_as_one_value_per_cell(mesh: PolyData):
    cells = mesh.celldata
    cells.data.set("v", np.array([[1.0, 2.0, 3.0, 4.0]]), location="cell")
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        values = mesh.pointdata.pull("v")
    assert values.shape == (4, 4)
    assert np.allclose(values, [1.0, 2.0, 3.0, 4.0])


# --------------------------------------------------------------------- classes


def test_attribute_maps_and_data_classes_raise():
    with pytest.raises(TypeError, match="_attr_map_` was removed in 4.0"):
        type("Cells", (Q4,), {"_attr_map_": {"density": "_density"}})
    with pytest.raises(TypeError, match="data_class` was removed in 4.0"):
        type("Cells", (Q4,), {"data_class": Q4})


def test_duplicate_labels_raise():
    with pytest.raises(ValueError, match="'Q4' .* already belongs to"):
        type("Other", (CellData2d,), {"label": "Q4", "Geometry": Q4.Geometry})
    assert celltypes["Q4"] is Q4


def test_dimension_of_the_geometry_is_checked():
    assert issubclass(Q4, CellData2d) and issubclass(H8, CellData3d)

    with pytest.raises(TypeError, match="base class of 2d cells"):

        class Wrong(CellData2d):
            Geometry = H8.Geometry


def test_shallow_copy_shares_the_data(mesh: PolyData):
    mesh.celldata._note = "a"
    result = mesh.celldata.__copy__()

    assert type(result) is Q4 and result._note == "a"
    assert result.container is None and mesh.celldata.container is mesh
    assert result.connectivity is mesh.celldata.connectivity
    # the fields are set independently
    result.t = 2.0
    assert not mesh.celldata.has_thickness


# --------------------------------------------------------------------- helpers


def _deprecated():
    warn_deprecated("old", "new")


def _changed():
    warn_change("This changes", stacklevel=caller_stacklevel())


def test_the_warnings_point_at_the_caller():
    with pytest.warns(DeprecationWarning, match="removed in 5.0") as record:
        _deprecated()
    assert record[0].filename == __file__
    assert "migration" in str(record[0].message)

    with pytest.warns(FutureWarning, match="This changes") as record:
        _changed()
    assert record[0].filename == __file__
