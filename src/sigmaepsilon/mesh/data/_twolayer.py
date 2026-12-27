"""
Support for cell types written before version 3.6, which hold their data in a separate
object, an instance of the class set as their `data_class`. It is removed in 4.0.
"""

import weakref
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
        db = self._db
        # its ids are the ones of the cells, which know their place in the mesh
        owner = db.__dict__.get("_id_owner_")
        if owner is None or owner() is not self:
            db.__dict__["_id_owner_"] = weakref.ref(self)
        return db

    @db.setter
    def db(self, value: Any) -> NoneType:
        self._db = value

    @property
    def _wrapped(self) -> Any:
        return self._db._wrapped

    @_wrapped.setter
    def _wrapped(self, value: Any) -> NoneType:
        self._db._wrapped = value

    # the fields are the ones of the data
    @property
    def _store(self) -> Any:
        return self._db._store

    @property
    def _frames_(self) -> Any:
        return self._db._frames_

    @_frames_.setter
    def _frames_(self, value: Any) -> NoneType:
        self._db._frames_ = value

    @property
    def _ragged_(self) -> Any:
        return self._db._ragged_

    def __getattr__(self, name: str) -> Any:
        if name == "_db":  # not set yet, e.g. while unpickling
            raise AttributeError(name)
        return getattr(self._db, name)
