"""
Labels and registries of cell types and container classes, and the metaclass of
the data classes.
"""

import warnings

import pytest

import sigmaepsilon.mesh.cells as cells
from sigmaepsilon.mesh import LineData, PointData, PolyData, TriMesh
from sigmaepsilon.mesh.cells import H8
from sigmaepsilon.mesh.data import CellData, PolyCell
from sigmaepsilon.mesh.data.meta import DataMeta
from sigmaepsilon.mesh.data.registry import ClassRegistry, celltypes, containers
from sigmaepsilon.mesh.helpers import meshio_to_celltype, vtk_to_celltype

LABELS = "L2 L3 T3 T6 Q4 Q8 Q9 H8 H27 TET4 TET10 W6 W18".split()


@pytest.fixture(autouse=True)
def restore_registries():
    """The classes defined by the tests are not kept."""
    state = [celltypes._classes, containers._classes, vtk_to_celltype]
    saved = [dict(d) for d in state + [meshio_to_celltype]]
    yield
    for d, original in zip(state + [meshio_to_celltype], saved):
        d.clear()
        d.update(original)


@pytest.mark.parametrize("label", LABELS)
def test_cell_types_are_registered(label):
    cls = getattr(cells, label)

    assert celltypes[label] is cls
    assert cls.label == label
    assert cls.base_label is None


def test_containers_are_registered():
    assert containers["PolyData"] is PolyData
    assert containers["LineData"] is LineData
    assert containers["TriMesh"] is TriMesh
    assert PolyData.base_label is None
    assert LineData.base_label == TriMesh.base_label == "PolyData"


def test_base_label_follows_from_the_inheritance():
    class Common(PolyCell):
        pass

    class H8Solid(Common, H8):
        label = "H8_Solid"

    class Unlabelled(H8Solid):
        pass

    class Mesh(PolyData):
        label = "Mesh"

    assert celltypes["H8_Solid"] is H8Solid
    assert H8Solid.base_label == "H8"
    assert Unlabelled.base_label == "H8_Solid"
    assert containers["Mesh"].base_label == "PolyData"
    # cell types and containers have separate namespaces
    assert "Mesh" not in celltypes and "H8_Solid" not in containers


def test_duplicate_label_warns_and_keeps_the_first_class():
    with pytest.warns(FutureWarning, match="already belongs to the cell type") as record:

        class Other(H8):
            label = "H8"

    assert record[0].filename == __file__
    assert celltypes["H8"] is H8

    with pytest.warns(FutureWarning, match="container class") as record:

        class OtherMesh(PolyData):
            label = "PolyData"

    assert record[0].filename == __file__
    assert containers["PolyData"] is PolyData


def test_class_can_be_defined_again():
    def define():
        class Cell(H8):
            label = "Cell"

        return Cell

    define()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cls = define()

    assert celltypes["Cell"] is cls


def test_unknown_label():
    registry = ClassRegistry("cell type")

    assert len(registry) == 0 and list(registry) == []
    with pytest.raises(KeyError, match="no cell type with the label 'H9'"):
        registry["H9"]


def test_one_metaclass():
    for cls in (PointData, CellData, PolyCell, H8):
        assert type(cls) is DataMeta


def test_geometry_is_checked():
    with pytest.raises(TypeError, match="does not implement"):

        class Wrong(PolyCell):
            class Geometry:
                pass
