from .geometry import CellGeometryProtocol
from .data import (
    PointDataProtocol,
    CellDataProtocol,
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
    "CellGeometryProtocol",
    "PolyDataT",
    "PointDataT",
    "CellDataT",
    # deprecated, resolved by __getattr__
    # pylint: disable=undefined-all-variable
    "ABC_PolyCell",
    "PolyDataLike",
    "PointDataLike",
    "CellDataLike",
    "PolyCellLike",
    "PolyCellProtocol",
    "GeometryProtocol",
]

__getattr__ = deprecated_names(
    __name__,
    {
        "ABC_PolyCell": ("sigmaepsilon.mesh.data.meta", "ABC_Data"),
        "PolyDataLike": ("sigmaepsilon.mesh.typing", "PolyDataT"),
        "PointDataLike": ("sigmaepsilon.mesh.typing", "PointDataT"),
        "CellDataLike": ("sigmaepsilon.mesh.typing", "CellDataT"),
        "PolyCellLike": ("sigmaepsilon.mesh.typing", "CellDataT"),
        "PolyCellProtocol": ("sigmaepsilon.mesh.typing", "CellDataProtocol"),
        "GeometryProtocol": ("sigmaepsilon.mesh.typing", "CellGeometryProtocol"),
    },
)
