"""
Support for cell types written before version 3.6, which hold their data in a separate
object, an instance of the class set as their `data_class`. It is removed in 4.0.
"""

from types import NoneType
from typing import Any, ClassVar

from .celldata import CellData

__all__ = ["TwoLayerCellData"]


class TwoLayerCellData(CellData):
    """
    Cell data that wraps an instance of `data_class`. `DataMeta` adds it to the bases
    of the classes that set `data_class`.
    """

    data_class: ClassVar[type]

    def __init__(self, *args, db=None, pointdata=None, container=None, **kwargs):
        self._db = type(self).data_class(*args, **kwargs) if db is None else db
        self._pointdata = pointdata
        self._container = container

    @property
    def db(self) -> Any:
        """The object that holds the data."""
        return self._db

    @db.setter
    def db(self, value: Any) -> NoneType:
        self._db = value

    @property
    def _wrapped(self) -> Any:
        return self._db._wrapped

    @_wrapped.setter
    def _wrapped(self, value: Any) -> NoneType:
        self._db._wrapped = value

    def __getattr__(self, name: str) -> Any:
        if name == "_db":  # not set yet, e.g. while unpickling
            raise AttributeError(name)
        return getattr(self._db, name)
