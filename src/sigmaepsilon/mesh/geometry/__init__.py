from .geometry import CellGeometry, CellGeometry1d, CellGeometry2d, CellGeometry3d
from .._deprecation import deprecated_names

__all__ = [
    "CellGeometry",
    "CellGeometry1d",
    "CellGeometry2d",
    "CellGeometry3d",
    # deprecated, resolved by __getattr__
    # pylint: disable=undefined-all-variable
    "PolyCellGeometry1d",
    "PolyCellGeometry2d",
    "PolyCellGeometry3d",
]

__getattr__ = deprecated_names(
    __name__,
    {
        "PolyCellGeometry": ("sigmaepsilon.mesh.geometry", "CellGeometry"),
        "PolyCellGeometry1d": ("sigmaepsilon.mesh.geometry", "CellGeometry1d"),
        "PolyCellGeometry2d": ("sigmaepsilon.mesh.geometry", "CellGeometry2d"),
        "PolyCellGeometry3d": ("sigmaepsilon.mesh.geometry", "CellGeometry3d"),
    },
)
