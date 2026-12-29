"""
The common base of point and cell data: a :class:`~.fields.FieldStore` with the core
fields the class declares in its `Schema` and the user fields, and the ways to reach
them.
"""

from collections.abc import Mapping
from typing import Any, ClassVar

import awkward as ak
import numpy as np
from numpy import ndarray

from ._state import deepcopy_from_state
from .fields import CoreFields, FieldHost, FieldSpec, FieldStore, UserFields
from .meta import DataMeta

__all__ = ["FieldHolder"]


class FieldHolder(metaclass=DataMeta):
    """
    The storage of the fields of point or cell data.

    - ``core`` is the view over the core fields, the ones the `Schema` of the class
      declares. Each of them has a generated property as well.
    - ``data`` is the view over the user fields, a mutable mapping with no naming
      rules. ``holder[name]`` is a shortcut for ``holder.data[name]``.

    See :mod:`~sigmaepsilon.mesh.data.fields` for the access API.
    """

    # True for cell data, whose fields have a location
    _cell_data_: ClassVar[bool] = False
    # the core field whose first write fixes the number of items
    _primary_: ClassVar[str | None] = None

    def __new__(cls, *args, **kwargs):
        obj = super().__new__(cls)
        obj.__dict__["_store"] = obj._new_store()
        return obj

    def _new_store(self) -> FieldStore:
        cls = type(self)
        fields = cls.Schema.fields()
        store = FieldStore(
            self._field_host,
            fields,
            primary=cls._primary_,
            computed=("id",) if "id" in fields else (),
        )
        store.on_change = self._fields_changed_
        return store

    def _field_host(self) -> FieldHost:
        """What the values of the fields are validated against."""
        return FieldHost(n_items=self._store.n_items or 0, cell_data=self._cell_data_)

    def _apply_defaults(self) -> None:
        """Gives the core fields without a value the default of their spec."""
        store = self._store
        for name, spec in type(self).Schema.fields().items():
            if spec.default is not None and not store.has_value(name, True):
                store.write(name, spec.default, core=True)

    @property
    def core(self) -> CoreFields:
        """The core fields, the ones the `Schema` of the class declares."""
        return self._store.core

    @property
    def data(self) -> UserFields:
        """The user fields."""
        return self._store.data

    def __len__(self) -> int:
        return self._store.n_items or 0

    # --------------------------------------------------------------------------------
    # access by name

    def __getitem__(self, key: str) -> ndarray:
        self._check_key(key)
        return self._store.data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._check_key(key)
        self._store.data[key] = value

    def __delitem__(self, key: str) -> None:
        self._check_key(key)
        del self._store.data[key]

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self._store.data

    @staticmethod
    def _check_key(key: Any) -> None:
        if not isinstance(key, str):
            raise TypeError(f"field names are strings, got {type(key).__name__}")

    # --------------------------------------------------------------------------------
    # attributes

    def __setattr__(self, name: str, value: Any) -> None:
        if (
            not name.startswith("_")
            and name not in self.__dict__
            and not hasattr(type(self), name)
        ):
            cls = type(self).__name__
            raise AttributeError(
                f"{cls!r} object has no attribute {name!r}; store a field with "
                f"`{cls}.data[{name!r}] = value`"
            )
        super().__setattr__(name, value)

    # --------------------------------------------------------------------------------
    # copying and pickling

    def __getstate__(self) -> dict:
        return self.__dict__.copy()

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        store = self._store
        store._host = self._field_host
        store.on_change = self._fields_changed_
        if store.is_declared("id"):
            # ids stored by the mesh before 4.0 are dropped, they are computed now
            store._computed = store._computed | {"id"}
            if store.has_value("id", True):
                store.remove("id", True)

    def __deepcopy__(self, memo: dict) -> "FieldHolder":
        return deepcopy_from_state(self, memo)

    def __copy__(self) -> "FieldHolder":
        result = type(self).__new__(type(self))
        result.__dict__.update(self.__dict__)
        result.__dict__["_store"] = store = self._store.copy(result._field_host)
        store.on_change = result._fields_changed_
        return result

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(n={len(self)}, core={list(self.core)}, "
            f"data={list(self.data)})"
        )

    @property
    def fields(self) -> list[str]:
        """
        Returns the names of the fields that have a value, as they are exported: the
        core fields first, then the user fields, all under their names. A user field
        with the name of a core field is exported as ``"data.<name>"``.

        Examples
        --------
        >>> import numpy as np
        >>> from sigmaepsilon.mesh import PointData
        >>> pd = PointData(x=np.zeros((2, 3)))
        >>> pd.data["T"] = np.ones(2)
        >>> pd.data["x"] = np.ones(2)
        >>> pd.fields
        ['x', 'T', 'data.x']
        """
        return self._export_names()

    # --------------------------------------------------------------------------------
    # names of the exports

    _USER_PREFIX: ClassVar[str] = "data."

    @classmethod
    def _export_name(cls, kind: str, name: str) -> str:
        """The name of a field in the exports and in `fields`."""
        if kind != "data":
            return name
        if (
            name in cls.Schema._fields
            or (cls._cell_data_ and name == "frames")
            or name.startswith(cls._USER_PREFIX)
        ):
            return cls._USER_PREFIX + name
        return name

    @classmethod
    def _export_target(cls, name: str) -> tuple[str, str]:
        """What a name of the exports stands for."""
        if name.startswith(cls._USER_PREFIX):
            return ("data", name[len(cls._USER_PREFIX) :])
        if name in cls.Schema._fields:
            return ("core", name)
        if cls._cell_data_ and name == "frames":
            return ("frames", name)
        return ("data", name)

    def _field_names(self, rename) -> list[str]:
        """
        The names of the fields that have a value: the primary field, the frames, the
        other core fields and the user fields, named by `rename(kind, name)`.
        """
        cls = type(self)
        core = [name for is_core, name in self._store.keys() if is_core]
        primary = cls._primary_
        if primary in core:
            core.remove(primary)
            core.insert(0, primary)
        if "id" not in core and "id" in cls.Schema._fields and self.has_id:
            core.append("id")  # computed
        names = [rename("core", name) for name in core]
        if self._frames_ is not None:
            i = 1 if primary in core else 0
            names.insert(i, rename("frames", "frames"))
        names.extend(
            rename("data", name) for is_core, name in self._store.keys() if not is_core
        )
        return names

    def _export_names(self) -> list[str]:
        return self._field_names(type(self)._export_name)

    def _export_read(self, name: str) -> ndarray:
        """Reads a field by its name in the exports."""
        target = self._export_target(name)
        if not self._has_target(target):
            raise KeyError(name)
        return self._read_target(target)

    def _export_write(self, name: str, value: Any) -> None:
        """Writes a field by its name in the exports, replacing a user field."""
        self._write_target(self._export_target(name), value)

    def _export_key(self, key: str) -> str:
        """
        The name in the exports of a field given by the caller. Raises `KeyError` for a
        field without a value.
        """
        if self._has_target(self._export_target(key)):
            return key
        raise KeyError(f"Field {key} not found.")

    def _export_spec(self, name: str) -> FieldSpec | None:
        """The spec of a field by its name in the exports, None for the frames."""
        kind, target = self._export_target(name)
        if kind == "frames":
            return None
        return self._store.spec(target, kind == "core")

    def _read_field(self, key: str) -> ndarray:
        """Reads a field given by the caller by its name in the exports."""
        return self._export_read(self._export_key(key))

    def _write_field(self, key: str, value: Any) -> None:
        """Writes a field given by the caller by its name in the exports."""
        self._write_target(self._export_target(key), value)

    def _export_load(self, columns: Mapping[str, Any]) -> None:
        """Replaces all fields with columns named as in the exports."""
        self.__dict__["_store"] = self._new_store()
        self.__dict__["_frames_"] = None
        columns = dict(columns)
        # the ids are computed from the place of the block in a mesh
        columns.pop("id", None)
        primary = type(self)._primary_
        if primary in columns:
            self._export_write(primary, columns.pop(primary))
        for key, value in columns.items():
            self._export_write(key, value)

    def _has_target(self, target: tuple[str, str]) -> bool:
        kind, name = target
        if target == ("core", "id"):
            return self.has_id
        if kind == "frames":
            return self._frames_ is not None
        return self._store.has_value(name, kind == "core")

    def _read_target(self, target: tuple[str, str]) -> ndarray:
        kind, name = target
        if target == ("core", "id"):
            return self.id
        if kind == "frames":
            return self._frames_.expand()
        return self._store.read(name, kind == "core")

    def _write_target(self, target: tuple[str, str], value: Any) -> None:
        kind, name = target
        if isinstance(value, (ak.Array, ak.Record)):
            value = ak.to_numpy(value)
        if kind == "frames":
            self._set_frames_(value)
        elif target == ("core", "id"):
            raise AttributeError(
                f"the ids of `{type(self).__name__}` are computed from the place of "
                "the block in its mesh, they can't be set"
            )
        elif kind == "core":
            self._store.write(name, value, core=True)
        else:
            # replaces the field, whatever it held before
            store = self._store
            if store.has_value(name, False):
                store.remove(name, False)
            location = "cell" if self._cell_data_ else None
            store.write(name, value, core=False, location=location)

    def _take(self, indices: Any) -> dict[str, Any]:
        """Returns the fields of some items, by their names in the exports."""
        result = {}
        for name in self._export_names():
            if name == "id":
                continue
            if self._export_target(name)[0] == "frames":
                result[name] = self._frames_.take(indices)
            else:
                result[name] = self._export_read(name)[indices]
        return result

    # --------------------------------------------------------------------------------
    # ids

    def _fields_changed_(self) -> None:
        """Drops the results the mesh cached from the fields."""
        container = self.__dict__.get("_container")
        if container is not None:
            container._clear_cache_()

    def _computed_id_(self) -> ndarray | None:
        """
        The global ids of the items, the offset of the block in its mesh plus the
        local indices, or None outside of a mesh.
        """
        container = self.__dict__.get("_container")
        if container is None:
            return None
        offset = container._id_offset_(self)
        if offset is None:
            return None
        return np.arange(offset, offset + len(self))

    # the frames of cell data, a `FrameStorage`
    _frames_: Any = None


def id_property(items: str) -> property:
    """
    Returns the property `id` of point or cell data: the global ids of the `items`,
    computed from the place of the block in its mesh.
    """

    def fget(self) -> ndarray | None:
        return self._computed_id_()

    doc = (
        f"The global ids of the {items}: the number of {items} of the blocks before "
        "this one in the mesh, in tree order, plus the local indices. They are "
        "computed when read, and cached while the mesh is locked, so moving a block "
        "in the tree changes no stored data. None outside of a mesh."
    )
    return property(fget, doc=doc)
