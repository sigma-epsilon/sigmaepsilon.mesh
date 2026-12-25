from typing import Iterable, Union, Any
from types import NoneType

from numpy import ndarray
from awkward import Array as akArray, Record as akRecord

from .._deprecation import warn_deprecated
from .export import ExportMixin
from .holder import FieldHolder

AwkwardLike = Union[akArray, akRecord]


__all__ = ["AkWrapper"]


class AkWrapper(ExportMixin, FieldHolder):
    """
    Deprecated, the base class of :class:`~sigmaepsilon.mesh.data.pointdata.PointData`
    and :class:`~sigmaepsilon.mesh.data.celldata.CellData`, kept until 4.0. Until
    version 3.7 it wrapped an Awkward record that held the data; it has no storage
    of its own anymore, see :class:`~sigmaepsilon.mesh.data.holder.FieldHolder`.

    An instance of the class itself is a holder of fields with one value per item,
    the number of items fixed by the first field.

    Parameters
    ----------
    wrap: awkward.Array, Optional
        A record of fields to start from. Default is None.
    fields: dict, Optional
        Fields to add, by name. Default is None.
    **kwargs: dict, Optional
        Every NumPy array among them is added as a field.
    """

    def __init__(
        self,
        *args,
        wrap: Any = None,
        fields: Iterable[str] | NoneType = None,
        **kwargs,
    ):
        if self.__class__ is AkWrapper:
            warn_deprecated("AkWrapper", "PointData")
        self._init_fields(wrap, fields, kwargs)

    def _init_fields(self, wrap: Any, fields: dict | NoneType, kwargs: dict) -> None:
        """Sets the fields as the constructor of version 3.6 did."""
        if wrap is not None:
            self._legacy_load(wrap)
            return
        fields = {} if fields is None else dict(fields)
        for key, value in kwargs.items():
            if isinstance(value, ndarray):
                fields.setdefault(key, value)
        for key, value in fields.items():
            self._write_any(key, value)

    @property
    def db(self) -> Any:
        """
        Deprecated, returns the fields under the names of version 3.6, as a stand-in
        of the Awkward record that held them.
        """
        warn_deprecated(f"{type(self).__name__}.db", f"{type(self).__name__}.core")
        return self._record
