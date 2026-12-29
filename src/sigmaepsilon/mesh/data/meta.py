"""
The metaclass of the data classes.
"""

from meshio._vtk_common import vtk_to_meshio_type

from sigmaepsilon.core.meta import ABCMeta_Weak

from .._deprecation import MIGRATION_GUIDE
from ..helpers import meshio_to_celltype, vtk_to_celltype
from ..typing.geometry import CellGeometryProtocol
from .registry import celltypes
from .schema import field_property, merge_schemas

__all__ = ["DataMeta"]


class DataMeta(ABCMeta_Weak):
    """
    Metaclass of the point and cell data classes and the cell types.

    - It merges the nested `Schema` of the class with the schemas of its bases, see
      :mod:`~sigmaepsilon.mesh.data.schema`, and generates a property for each core
      field the class declares.
    - It rejects the attribute maps (`_attr_map_`) and the `data_class` of the cell
      types of version 3, with a `TypeError`.
    - It registers cell types by their `label`, see
      :class:`~sigmaepsilon.mesh.data.registry.ClassRegistry`.
    - It checks the nested `Geometry` of cell types, and registers them by the VTK
      and meshio identifiers of the geometry. An identifier is registered once, by
      the first class that has it: these are the cell types of `sigmaepsilon.mesh`,
      which are imported with the package. A subclass, such as a finite element of
      another package, doesn't change what files are read as.
    """

    def __new__(metaclass, name, bases, namespace, *args, **kwargs):
        metaclass._reject_version_3(name, namespace)

        declared_schema = namespace.pop("Schema", None)
        cls = super().__new__(metaclass, name, bases, namespace, *args, **kwargs)
        cls.Schema = merge_schemas(cls, declared_schema)
        for field in cls.Schema.fields():
            if field not in cls.__dict__ and cls.Schema.owner(field).cls is cls:
                setattr(cls, field, field_property(field, cls.Schema.spec(field)))

        if namespace.get("Geometry", None):
            metaclass._register_geometry(cls)

        celltypes.register(cls)

        return cls

    @staticmethod
    def _reject_version_3(name: str, namespace: dict) -> None:
        if "_attr_map_" in namespace:
            raise TypeError(
                f"`{name}._attr_map_` was removed in 4.0, declare the fields of the "
                f"class in a nested `Schema`. See {MIGRATION_GUIDE}."
            )
        if "data_class" in namespace:
            raise TypeError(
                f"`{name}.data_class` was removed in 4.0, derive `{name}` from the "
                f"class of the data instead. See {MIGRATION_GUIDE}."
            )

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
    Base class of the classes that use `DataMeta`.
    """

    __slots__ = ()
