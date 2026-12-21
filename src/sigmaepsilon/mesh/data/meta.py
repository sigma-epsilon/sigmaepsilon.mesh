"""
The metaclass of the data classes.
"""

from meshio._vtk_common import vtk_to_meshio_type

from sigmaepsilon.core.meta import ABCMeta_Weak

from ..helpers import meshio_to_celltype, vtk_to_celltype
from ..typing.geometry import GeometryProtocol
from .registry import celltypes

__all__ = ["DataMeta"]


class DataMeta(ABCMeta_Weak):
    """
    Metaclass of the point and cell data classes and the cell types.

    - It merges the attribute maps of the class and its base classes. If a name is
      declared more than once, the class that comes first in the method resolution
      order wins.
    - It registers cell types by their `label`, see
      :class:`~sigmaepsilon.mesh.data.registry.ClassRegistry`.
    - It checks the nested `Geometry` of cell types, and registers them by the VTK
      and meshio identifiers of the geometry.
    """

    def __new__(metaclass, name, bases, namespace, *args, **kwargs):
        cls = super().__new__(metaclass, name, bases, namespace, *args, **kwargs)
        cls._declared_attr_map_ = dict(namespace.get("_attr_map_", {}))
        cls._attr_map_ = {}
        for base in reversed(cls.__mro__):
            cls._attr_map_.update(base.__dict__.get("_declared_attr_map_", {}))

        if namespace.get("Geometry", None):
            metaclass._register_geometry(cls)

        celltypes.register(cls)

        return cls

    @staticmethod
    def _register_geometry(cls: type) -> None:
        if not isinstance(cls.Geometry, GeometryProtocol):
            raise TypeError(
                f"The attached geometry class {cls.Geometry} of {cls} "
                "does not implement PolyCellGeometry"
            )

        vtk_cell_id = getattr(cls.Geometry, "vtk_cell_id", None)
        if isinstance(vtk_cell_id, int):
            vtk_to_celltype[vtk_cell_id] = cls
            meshio_to_celltype[vtk_to_meshio_type[vtk_cell_id]] = cls


class ABC_Data(metaclass=DataMeta):
    """
    Base class of the classes that use `DataMeta`. Kept for the deprecated names
    `ABC_AkWrapper` and `ABC_PolyCell`.
    """

    __slots__ = ()
