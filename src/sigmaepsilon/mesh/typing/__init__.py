from .geometry import GeometryProtocol
from .data import (
    PointDataProtocol,
    CellDataProtocol,
    PolyCellProtocol,
    PolyDataProtocol,
    PolyDataT,
    PointDataT,
    CellDataT,
)
from .._deprecation import deprecated_names

__all__ = [
    "PointDataProtocol",
    "PolyDataProtocol",
    "CellDataProtocol",
    "GeometryProtocol",
    "PolyCellProtocol",
    "PolyDataT",
    "PointDataT",
    "CellDataT",
    # deprecated
    "ABC_PolyCell",
    "PolyDataLike",
    "PointDataLike",
    "CellDataLike",
    "PolyCellLike",
]

__getattr__ = deprecated_names(
    __name__,
    {
        "ABC_PolyCell": ("sigmaepsilon.mesh.data.meta", "ABC_Data"),
        "PolyDataLike": ("sigmaepsilon.mesh.typing", "PolyDataT"),
        "PointDataLike": ("sigmaepsilon.mesh.typing", "PointDataT"),
        "CellDataLike": ("sigmaepsilon.mesh.typing", "CellDataT"),
        "PolyCellLike": ("sigmaepsilon.mesh.typing", "CellDataT"),
    },
)
