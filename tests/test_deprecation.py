"""
Deprecated names: they resolve to the new objects and warn on behalf of the caller.
"""

import subprocess
import sys
from importlib import import_module

import pytest

DEPRECATED = [
    ("typing", "PolyDataLike", "typing", "PolyDataT"),
    ("typing", "PointDataLike", "typing", "PointDataT"),
    ("typing", "CellDataLike", "typing", "CellDataT"),
    ("typing", "PolyCellLike", "typing", "CellDataT"),
    ("typing", "ABC_PolyCell", "data.meta", "ABC_Data"),
    ("typing.data", "PolyDataLike", "typing", "PolyDataT"),
    ("typing.data", "PolyCellLike", "typing", "CellDataT"),
    ("typing.abcakwrapper", "ABCMeta_AkWrapper", "data.meta", "DataMeta"),
    ("typing.abcakwrapper", "ABC_AkWrapper", "data.meta", "ABC_Data"),
    ("typing.abcpolycell", "ABCMeta_PolyCell", "data.meta", "DataMeta"),
    ("typing.abcpolycell", "ABC_PolyCell", "data.meta", "ABC_Data"),
    ("data.celldata", "PolyDataLike", "typing", "PolyDataT"),
    ("data.celldata", "PointDataLike", "typing", "PointDataT"),
    ("typing", "PolyCellProtocol", "typing", "CellDataProtocol"),
    ("typing", "GeometryProtocol", "typing", "CellGeometryProtocol"),
    ("typing.data", "PolyCellProtocol", "typing", "CellDataProtocol"),
    ("typing.geometry", "GeometryProtocol", "typing", "CellGeometryProtocol"),
    ("data", "PolyCell", "data", "CellData"),
    ("data.polycell", "PolyCell", "data", "CellData"),
    ("geometry", "PolyCellGeometry1d", "geometry", "CellGeometry1d"),
    ("geometry", "PolyCellGeometry2d", "geometry", "CellGeometry2d"),
    ("geometry", "PolyCellGeometry3d", "geometry", "CellGeometry3d"),
    ("geometry.geometry", "PolyCellGeometry", "geometry", "CellGeometry"),
    ("geometry.geometry", "PolyCellGeometry3d", "geometry", "CellGeometry3d"),
    ("data.polycell", "MeshDataLike", "typing", "PolyDataT"),
    ("data.polycell", "PointDataLike", "typing", "PointDataT"),
]


@pytest.mark.parametrize("module, old, new_module, new", DEPRECATED)
def test_old_name_warns_and_returns_the_new_object(module, old, new_module, new):
    module = import_module(f"sigmaepsilon.mesh.{module}")
    expected = getattr(import_module(f"sigmaepsilon.mesh.{new_module}"), new)

    with pytest.warns(DeprecationWarning) as record:
        value = getattr(module, old)

    assert value is expected
    assert len(record) == 1
    assert record[0].filename == __file__
    message = str(record[0].message)
    assert old in message and new in message
    assert "removed in 4.0" in message and "migration" in message


def test_import_statement_warns_at_the_line_of_the_caller():
    with pytest.warns(DeprecationWarning) as record:
        from sigmaepsilon.mesh.typing import PointDataLike  # noqa: F401

    assert {r.filename for r in record} == {__file__}


def test_unknown_names_raise():
    with pytest.raises(AttributeError, match="has no attribute 'nothing'"):
        import_module("sigmaepsilon.mesh.typing").nothing


def test_importing_the_package_uses_no_deprecated_names():
    code = (
        "import warnings; import sigmaepsilon.core; "
        "warnings.filterwarnings('error', category=DeprecationWarning, "
        "message='`sigmaepsilon'); "
        "import sigmaepsilon.mesh, sigmaepsilon.mesh.cells, "
        "sigmaepsilon.mesh.plotting, sigmaepsilon.mesh.recipes"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
