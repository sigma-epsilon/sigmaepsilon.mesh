"""
Compatibility with the storage of point and cell data before version 3.7, where the
data of a block was an Awkward record whose fields had internal names (``"__x"``,
``"_topology"``, ...) given by the attribute maps of the classes. Removed in 4.0.

- :class:`LegacyArray` is what reads by name return, a NumPy array that still has the
  `to_numpy` method of the Awkward arrays returned before.
- :class:`LegacyRecord` stands in for the Awkward record: ``cd._wrapped`` and
  ``pd.db`` return one. It reads and writes the fields under their internal names.
- :class:`GuardedUserFields` is the ``data`` of point and cell data. It rejects
  writes under the internal names, so that a user field can't take the name a field
  is exported under.

The internal name of a core field comes from the attribute map of the class, e.g.
``"_topology"`` for ``connectivity``. Other internal names of an attribute map, such
as the ones of a subclass written for 3.6, are user fields under the public name of
the map, and any other name is a user field under that name.
"""

from typing import Any, Iterator, Mapping

import awkward as ak
import numpy as np
from numpy import ndarray

from .._deprecation import warn_change
from .fields import FieldSpec, FieldStore, Location, UserFields

__all__ = [
    "GuardedUserFields",
    "LegacyArray",
    "LegacyRecord",
    "as_legacy_array",
    "legacy_value",
    "ragged_value",
]


class LegacyArray(np.ndarray):
    """
    A NumPy array returned by the reads of fields by name. Until version 3.7 these
    reads returned Awkward arrays, so it also has their `to_numpy` method, which
    warns. Arithmetic on it returns plain NumPy arrays.
    """

    def to_numpy(self, allow_missing: bool = True) -> ndarray:
        """
        Deprecated, the array is a NumPy array already. Returns it as a plain one.
        """
        warn_change(
            "Calling `to_numpy()` on the value of a field is deprecated, the value is "
            "a NumPy array since 3.7; it is removed in 4.0",
            DeprecationWarning,
        )
        return self.view(ndarray)

    def __repr__(self) -> str:
        return repr(self.view(ndarray))

    def __array_wrap__(self, array, context=None, return_scalar=None):
        if isinstance(array, ndarray):
            array = array.view(ndarray)
        # NumPy 1 doesn't pass `return_scalar`, and gives scalars for 0-d results
        if return_scalar is None:
            return_scalar = np.ndim(array) == 0
        if return_scalar:
            return array[()]
        return array


def as_legacy_array(value: ndarray) -> LegacyArray:
    """Returns a view of an array as a :class:`LegacyArray`."""
    return np.asarray(value).view(LegacyArray)


def legacy_value(value: Any) -> Any:
    """
    Returns a value written under an internal name as something the fields accept:
    an Awkward array as a NumPy array, if it is regular.
    """
    if isinstance(value, LegacyArray):
        return value.view(ndarray)
    if isinstance(value, ak.Array):
        try:
            return ak.to_numpy(value)
        except ValueError as error:
            raise ValueError(
                "fields hold regular arrays since 3.7, this Awkward array is jagged: "
                f"{error}"
            ) from error
    return value


def ragged_value(value: Any) -> ak.Array | None:
    """
    Returns a value as an Awkward array if it is ragged, a list of lists of
    different lengths for instance, None otherwise.
    """
    if isinstance(value, ndarray) or not isinstance(value, (list, tuple, ak.Array)):
        return None
    try:
        array = ak.Array(value)
    except Exception:
        return None
    if array.ndim < 2:
        return None
    try:
        ak.to_numpy(array)
    except ValueError:
        return array
    return None


class LegacyRecord:
    """
    Stands in for the Awkward record that held the data of a block before version
    3.7. It has the parts of its API that other packages used: `fields`, reading,
    writing and deleting a field by its internal name, `len`, `in`, and `to_list`.
    Anything else is answered by an Awkward record built from the fields. Reads
    also take the names of :attr:`FieldHolder.fields`, which are the names of the
    exports since 3.7.

    Parameters
    ----------
    holder: FieldHolder
        The point or cell data whose fields are reached.
    """

    __slots__ = ("_holder",)

    def __init__(self, holder: Any):
        self._holder = holder

    @property
    def fields(self) -> list[str]:
        """The internal names of the fields that have a value."""
        return self._holder._legacy_fields()

    def __len__(self) -> int:
        return len(self._holder)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self.fields

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str):
            value = self._holder._legacy_read(key)
            return value if isinstance(value, ak.Array) else as_legacy_array(value)
        if isinstance(key, (list, tuple)) and all(isinstance(k, str) for k in key):
            return self._zip(key)
        return self.to_ak()[key]

    def __setitem__(self, key: str, value: Any) -> None:
        if not isinstance(key, str):
            raise TypeError(f"field names are strings, got {type(key).__name__}")
        self._holder._legacy_write(key, value)

    def __delitem__(self, key: str) -> None:
        self._holder._legacy_remove(key)

    def __iter__(self) -> Iterator[Any]:
        return iter(self.to_ak())

    def _zip(self, keys: list[str]) -> ak.Array:
        columns = {k: _column(self._holder._legacy_read(k)) for k in keys}
        if not columns:
            return ak.Array(np.empty(len(self._holder)))[:0]
        return ak.zip(columns, depth_limit=1)

    def to_ak(self) -> ak.Array:
        """The fields as an Awkward array of records, under their internal names."""
        return self._zip(self.fields)

    def to_list(self) -> list:
        """The fields as a list of records, under their internal names."""
        return self.to_ak().to_list()

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        if name in self.fields:
            return self[name]
        return getattr(self.to_ak(), name)

    def __repr__(self) -> str:
        return f"LegacyRecord({self.fields})"


def _column(value: Any) -> Any:
    return value if isinstance(value, ak.Array) else np.asarray(value)


class GuardedUserFields(UserFields):
    """
    The user fields of point or cell data until 4.0. Writes under an internal name of
    the attribute map of the class (``"_topology"``, ``"__x"``, fem's ``"_K"``) raise
    `ValueError`: until 3.6 these were the names of the fields in the record and in
    the exports, so a user field under one of them would clash with the field it
    names. Reads aren't affected.

    Parameters
    ----------
    store: :class:`~.fields.FieldStore`
        The storage of the fields.
    internal: Mapping[str, str]
        The internal names, mapped to what to use instead.
    owner: str
        The name of the class, for the messages.

    Examples
    --------
    >>> import numpy as np
    >>> from sigmaepsilon.mesh import PointData
    >>> pd = PointData(x=np.zeros((2, 3)))
    >>> pd.data["__x"] = np.ones(2)
    Traceback (most recent call last):
    ...
    ValueError: '__x' is the internal name of a field until 3.6, it can't be the name of a user field; use `PointData.x`, or another name
    """

    __slots__ = ("_internal", "_owner")

    def __init__(self, store: FieldStore, internal: Mapping[str, str], owner: str):
        super().__init__(store)
        self._internal = internal
        self._owner = owner

    def set(
        self,
        name: str,
        value: Any,
        *,
        spec: FieldSpec | None = None,
        location: Location | None = None,
        at: Any = None,
    ) -> None:
        self._check_name(name)
        replacement = self._internal.get(name)
        if replacement is not None:
            raise ValueError(
                f"{name!r} is the internal name of a field until 3.6, it can't be the "
                f"name of a user field; use `{self._owner}.{replacement}`, or another "
                "name"
            )
        super().set(name, value, spec=spec, location=location, at=at)
