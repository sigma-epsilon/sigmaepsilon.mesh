"""
The metaclass of the data classes.
"""

import warnings

from meshio._vtk_common import vtk_to_meshio_type

from sigmaepsilon.core.meta import ABCMeta_Weak

from .._deprecation import MIGRATION_GUIDE, REMOVED_IN
from ..helpers import meshio_to_celltype, vtk_to_celltype
from ..typing.geometry import CellGeometryProtocol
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
    - A class that sets `data_class` is a cell type written before version 3.6, with
      its data in a separate object. It keeps working in 3.x, with a warning.
    - It checks the nested `Geometry` of cell types, and registers them by the VTK
      and meshio identifiers of the geometry. An identifier is registered once, by
      the first class that has it: these are the cell types of `sigmaepsilon.mesh`,
      which are imported with the package. A subclass, such as a finite element of
      another package, doesn't change what files are read as.
    """

    def __new__(metaclass, name, bases, namespace, *args, **kwargs):
        if "data_class" in namespace:
            bases = metaclass._adapt_two_layer_class(name, bases, namespace)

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
    def _adapt_two_layer_class(name: str, bases: tuple, namespace: dict) -> tuple:
        """
        Prepares the creation of a cell type that has a separate class for its data.
        Returns the bases of the class.
        """
        from .celldata import CellData
        from ._twolayer import TwoLayerCellData

        warnings.warn(
            f"`{name}.data_class` is deprecated, derive `{name}` from the class of the "
            f"data instead; it is removed in {REMOVED_IN}. See {MIGRATION_GUIDE}.",
            DeprecationWarning,
            stacklevel=3,
        )

        # the fields are the ones of the data
        data_map = namespace["data_class"]._attr_map_
        namespace["_attr_map_"] = {**data_map, **namespace.get("_attr_map_", {})}

        if any(issubclass(base, TwoLayerCellData) for base in bases):
            return bases

        i = next(
            (i for i, base in enumerate(bases) if issubclass(base, CellData)), None
        )
        if i is None:
            return bases
        return (*bases[:i], TwoLayerCellData, *bases[i:])

    @staticmethod
    def _register_geometry(cls: type) -> None:
        if not isinstance(cls.Geometry, CellGeometryProtocol):
            raise TypeError(
                f"The attached geometry class {cls.Geometry} of {cls} "
                "does not implement CellGeometryProtocol"
            )

        vtk_cell_id = getattr(cls.Geometry, "vtk_cell_id", None)
        if isinstance(vtk_cell_id, int):
            vtk_to_celltype.setdefault(vtk_cell_id, cls)
            meshio_to_celltype.setdefault(vtk_to_meshio_type[vtk_cell_id], cls)


class ABC_Data(metaclass=DataMeta):
    """
    Base class of the classes that use `DataMeta`. Kept for the deprecated names
    `ABC_AkWrapper` and `ABC_PolyCell`.
    """

    __slots__ = ()
