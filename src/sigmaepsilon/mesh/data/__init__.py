from .polydata import PolyData
from .pointdata import PointData
from .celldata import CellData, CellData1d, CellData2d, CellData3d
from .linedata import LineData
from .trimesh import TriMesh
from .blockconfig import Attrs, Style, BlockConfig, Cascade
from .._deprecation import deprecated_names

__all__ = [
    "PointData",
    "CellData",
    "CellData1d",
    "CellData2d",
    "CellData3d",
    "PolyData",
    "LineData",
    "TriMesh",
    "Attrs",
    "Style",
    "BlockConfig",
    "Cascade",
    # deprecated, resolved by __getattr__
    # pylint: disable=undefined-all-variable
    "PolyCell",
]

__getattr__ = deprecated_names(
    __name__, {"PolyCell": ("sigmaepsilon.mesh.data", "CellData")}
)
