"""Deprecated names, see :mod:`sigmaepsilon.mesh.data.celldata`."""

from .._deprecation import deprecated_names

__all__ = ["PolyCell"]

__getattr__ = deprecated_names(
    __name__,
    {
        "PolyCell": ("sigmaepsilon.mesh.data.celldata", "CellData"),
        "PointDataLike": ("sigmaepsilon.mesh.typing", "PointDataT"),
        "MeshDataLike": ("sigmaepsilon.mesh.typing", "PolyDataT"),
    },
)
