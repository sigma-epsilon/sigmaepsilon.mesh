"""
The common base of point and cell data: a :class:`~.fields.FieldStore` with the core
fields the class declares in its `Schema` and the user fields, and the ways to reach
them.

Until 4.0 it also keeps the storage API of version 3.6 working, see
:mod:`~sigmaepsilon.mesh.data.compat`: reads and writes by internal name, the
attribute fall-through to the Awkward record, and attributes that don't store data.
"""

from collections.abc import Mapping
from typing import Any, ClassVar

import awkward as ak
import numpy as np
from numpy import ndarray

from .._deprecation import caller_stacklevel, warn_change, warn_deprecated
from ._state import deepcopy_from_state
from .compat import (
    GuardedUserFields,
    LegacyRecord,
    as_legacy_array,
    legacy_value,
    ragged_value,
)
from .fields import (
    CoreFields,
    FieldHost,
    FieldSpec,
    FieldStore,
    UserFields,
    infer_spec,
)
from .meta import DataMeta

__all__ = ["FieldHolder"]

# the public attributes of an Awkward array, reached by the fall-through until 4.0
_AWKWARD_ATTRIBUTES = frozenset(a for a in dir(ak.Array) if not a.startswith("_"))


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
    # public names of the attribute map that are not the names of the core fields
    _legacy_aliases_: ClassVar[dict[str, str]] = {}

    def __new__(cls, *args, **kwargs):
        obj = super().__new__(cls)
        obj.__dict__["_store"] = obj._new_store()
        obj.__dict__["_ragged_"] = {}  # ragged user fields of 3.6, until 4.0
        return obj

    def _new_store(self) -> FieldStore:
        cls = type(self)
        store = FieldStore(self._field_host, cls.Schema.fields(), primary=cls._primary_)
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
        """
        The user fields. Until 4.0, the internal names of the fields of version 3.6
        (``"__x"``, ``"_topology"``, ...) can't be the names of user fields.
        """
        cls = type(self)
        internal = {
            key: cls._replacement_of(cls._public_target(public))
            for key, public in cls._legacy_names().items()
        }
        return GuardedUserFields(self._store, internal, cls.__name__)

    def __len__(self) -> int:
        return self._store.n_items or 0

    # --------------------------------------------------------------------------------
    # access by name

    def __getitem__(self, key: str) -> ndarray:
        if not isinstance(key, str):
            warn_change(
                f"Indexing `{type(self).__name__}` with anything but the name of a "
                "field is deprecated; it raises TypeError from 4.0",
                DeprecationWarning,
            )
            return self._record[key]
        store = self._store
        if store.has_value(key, False):
            return as_legacy_array(store.read(key, False))
        if key in self._ragged_:
            return self._ragged_[key]
        target = self._legacy_key_target(key)
        if target is not None and self._has_target(target):
            self._warn_legacy_key(key, target)
            return as_legacy_array(self._read_target(target))
        raise KeyError(key)

    def __setitem__(self, key: str, value: Any) -> None:
        if not isinstance(key, str):
            raise TypeError(f"field names are strings, got {type(key).__name__}")
        target = self._legacy_target(key)
        if target is None:
            if key in self._ragged_ or ragged_value(value) is not None:
                self._write_target(("data", key), value)
            else:
                self._set_user_field(key, value)
            return
        kind, name = target
        cls = type(self).__name__
        if kind != "data":
            raise ValueError(
                f"{key!r} is the internal name of the core field {name!r}; set it as "
                f"`{cls}.{name}`, or give the user field another name"
            )
        self._warn_legacy_key(key, target)
        self._write_target(target, value)

    def _set_user_field(self, key: str, value: Any) -> None:
        store = self._store
        try:
            store.data[key] = value
        except (ValueError, TypeError) as error:
            if not store.has_value(key, False):
                raise
            # until 3.6 a write replaced the field, whatever it held before
            location = "cell" if self._cell_data_ else None
            try:
                infer_spec(legacy_value(value), self._field_host(), location=location)
            except (ValueError, TypeError):
                raise error from None
            cls = type(self).__name__
            warn_change(
                f"The value doesn't fit the spec of the user field {key!r} of `{cls}`, "
                f"so `{cls}[{key!r}] = value` replaces the field; it raises from 4.0. "
                f"Delete the field first, or use `{cls}.data`, which raises already",
                stacklevel=3,
            )
            self._write_target(("data", key), value)

    def __delitem__(self, key: str) -> None:
        if not isinstance(key, str):
            raise TypeError(f"field names are strings, got {type(key).__name__}")
        if key in self._store.data:
            del self._store.data[key]
            return
        if key in self._ragged_:
            del self._ragged_[key]
            return
        target = self._legacy_target(key)
        if target is not None and target[0] == "data":
            self._warn_legacy_key(key, target)
            self._legacy_remove(key)
            return
        raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        if key in self._store.data or key in self._ragged_:
            return True
        target = self._legacy_key_target(key)
        return target is not None and self._has_target(target)

    # --------------------------------------------------------------------------------
    # attributes

    def __getattr__(self, name: str) -> Any:
        # only called if the usual lookup fails
        if name.startswith("_"):
            raise AttributeError(name)
        store = self.__dict__.get("_store")
        if store is None:
            raise AttributeError(name)
        cls = type(self).__name__
        if store.has_value(name, False):
            warn_change(
                f"Reading the user field {name!r} as the attribute `{cls}.{name}` is "
                f"deprecated, use `{cls}.data[{name!r}]`; it raises AttributeError "
                "from 4.0"
            )
            return as_legacy_array(store.read(name, False))
        if name in self.__dict__.get("_ragged_", {}):
            warn_change(
                f"Reading the user field {name!r} as the attribute `{cls}.{name}` is "
                f"deprecated, use `{cls}[{name!r}]`; it raises AttributeError from 4.0"
            )
            return self._ragged_[name]
        # the public names of the attribute maps that stand for core fields are
        # properties, so they never get here
        if name in _AWKWARD_ATTRIBUTES:
            warn_change(
                f"`{cls}.{name}` is an attribute of the Awkward record that held the "
                "data until 3.6; it raises AttributeError from 4.0. Use the fields "
                f"in `{cls}.core` and `{cls}.data`"
            )
            return getattr(self._record.to_ak(), name)
        raise AttributeError(f"{cls!r} object has no attribute {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        if (
            not name.startswith("_")
            and name not in self.__dict__
            and not hasattr(type(self), name)
        ):
            cls = type(self).__name__
            warn_change(
                f"Setting the undeclared attribute `{cls}.{name}` stores no data, store "
                f"a field with `{cls}.data[{name!r}] = value`; it raises "
                "AttributeError from 4.0"
            )
        super().__setattr__(name, value)

    # --------------------------------------------------------------------------------
    # copying and pickling

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state.pop("_id_owner_", None)  # a weak reference, set again by the owner
        return state

    def __setstate__(self, state: dict) -> None:
        state = dict(state)
        record = state.pop("_wrapped", None)  # pickled by 3.6
        state.setdefault("_ragged_", {})
        self.__dict__.update(state)
        store = self.__dict__.get("_store")
        if store is None or record is not None:
            self.__dict__["_store"] = store = self._new_store()
            if record is not None:
                self._legacy_load(record)
        store._host = self._field_host
        store.on_change = self._fields_changed_
        if not state.get("_id_set_") and store.has_value("id", True):
            # ids stored by the mesh before 3.8, they are computed now
            store.remove("id", True)

    def __deepcopy__(self, memo: dict) -> "FieldHolder":
        return deepcopy_from_state(self, memo)

    def __copy__(self) -> "FieldHolder":
        result = type(self).__new__(type(self))
        result.__dict__.update(self.__dict__)
        result.__dict__["_store"] = store = self._store.copy(result._field_host)
        store.on_change = result._fields_changed_
        result.__dict__["_ragged_"] = dict(self._ragged_)
        return result

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(n={len(self)}, core={list(self.core)}, "
            f"data={list(self.data)})"
        )

    # --------------------------------------------------------------------------------
    # the storage API of version 3.6, see `compat`

    @property
    def _record(self) -> LegacyRecord:
        """The fields under their internal names, without a warning."""
        return LegacyRecord(self)

    @property
    def _wrapped(self) -> LegacyRecord | None:
        """Deprecated, the stand-in of the Awkward record that held the data."""
        warn_deprecated(
            f"{type(self).__name__}._wrapped", f"{type(self).__name__}.core"
        )
        if self._store.n_items is None and not self._store.keys():
            return None
        return LegacyRecord(self)

    @_wrapped.setter
    def _wrapped(self, value: Any) -> None:
        warn_deprecated(
            f"{type(self).__name__}._wrapped", f"{type(self).__name__}.core"
        )
        self._legacy_load(value)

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
        names.extend(rename("data", name) for name in self._ragged_)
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
        The name in the exports of a field given by the caller. The internal names of
        3.6 are mapped with a warning. Raises `KeyError` for a field without a value.
        """
        target = self._export_target(key)
        if self._has_target(target):
            return key
        target = self._legacy_key_target(key)
        if target is not None and self._has_target(target):
            cls = type(self)
            name = cls._export_name(*target)
            cls._warn_internal_name(key, name)
            return name
        raise KeyError(f"Field {key} not found.")

    @classmethod
    def _warn_internal_name(cls, key: str, name: str) -> None:
        warn_change(
            f"Naming the field {name!r} of `{cls.__name__}` by its internal name "
            f"{key!r} is deprecated, use {name!r}; it is removed in 4.0",
            DeprecationWarning,
            stacklevel=caller_stacklevel(),
        )

    def _export_spec(self, name: str) -> FieldSpec | None:
        """
        The spec of a field by its name in the exports, None for the frames and the
        ragged fields, which have none.
        """
        kind, target = self._export_target(name)
        if kind == "frames" or (kind == "data" and target in self._ragged_):
            return None
        return self._store.spec(target, kind == "core")

    def _read_field(self, key: str) -> ndarray:
        """
        Reads a field given by the caller by its name in the exports, or by its
        internal name of 3.6 with a warning.
        """
        return self._export_read(self._export_key(key))

    def _write_field(self, key: str, value: Any) -> None:
        """
        Writes a field given by the caller by its name in the exports, or by its
        internal name of 3.6 with a warning.
        """
        target = self._legacy_target(key)
        if target is None:
            target = self._export_target(key)
        else:
            cls = type(self)
            cls._warn_internal_name(key, cls._export_name(*target))
        self._write_target(target, value)

    def _export_load(self, columns: Mapping[str, Any]) -> None:
        """Replaces all fields with columns named as in the exports."""
        self.__dict__["_store"] = self._new_store()
        self.__dict__["_frames_"] = None
        self.__dict__["_ragged_"] = {}
        columns = dict(columns)
        # the ids are computed from the place of the block in a mesh
        columns.pop("id", None)
        primary = type(self)._primary_
        if primary in columns:
            self._export_write(primary, columns.pop(primary))
        for key, value in columns.items():
            self._export_write(key, value)

    @classmethod
    def _legacy_names(cls) -> dict[str, str]:
        """Maps the internal names of the attribute map to its public names."""
        return {internal: public for public, internal in cls._attr_map_.items()}

    @classmethod
    def _public_target(cls, public: str) -> tuple[str, str]:
        """What a public name of the attribute map stands for."""
        name = cls._legacy_aliases_.get(public, public)
        if name in cls.Schema._fields:
            return ("core", name)
        if name == "frames" and cls._cell_data_:
            return ("frames", name)
        return ("data", public)

    @classmethod
    def _legacy_target(cls, key: str) -> tuple[str, str] | None:
        """What an internal name stands for, or None if it is not one."""
        public = cls._legacy_names().get(key)
        return None if public is None else cls._public_target(public)

    @classmethod
    def _legacy_key_target(cls, key: str) -> tuple[str, str] | None:
        """What an internal or a public name of the attribute map stands for."""
        target = cls._legacy_target(key)
        if target is None and key in cls._attr_map_:
            target = cls._public_target(key)
        return target

    @classmethod
    def _internal_name(cls, kind: str, name: str) -> str:
        """The name of a field in the exports and in `fields`."""
        if kind == "data":
            internal = cls._attr_map_.get(name)
            if internal is not None and cls._public_target(name)[0] == "data":
                return internal
            return name
        public = {v: k for k, v in cls._legacy_aliases_.items()}.get(name, name)
        return cls._attr_map_.get(public, name)

    @staticmethod
    def _replacement_of(target: tuple[str, str]) -> str:
        kind, name = target
        return f"data[{name!r}]" if kind == "data" else name

    def _replacement(self, target: tuple[str, str]) -> str:
        return self._replacement_of(target)

    def _warn_legacy_key(self, key: str, target: tuple[str, str]) -> None:
        cls = type(self).__name__
        warn_deprecated(
            f"{cls}[{key!r}]", f"{cls}.{self._replacement(target)}", stacklevel=3
        )

    def _has_target(self, target: tuple[str, str]) -> bool:
        kind, name = target
        if target == ("core", "id"):
            return self.has_id
        if kind == "frames":
            return self._frames_ is not None
        if kind == "data" and name in self._ragged_:
            return True
        return self._store.has_value(name, kind == "core")

    def _read_target(self, target: tuple[str, str]) -> ndarray:
        kind, name = target
        if target == ("core", "id"):
            return self.id
        if kind == "frames":
            return self._frames_.expand()
        if kind == "data" and name in self._ragged_:
            return self._ragged_[name]
        return self._store.read(name, kind == "core")

    def _write_target(self, target: tuple[str, str], value: Any) -> None:
        kind, name = target
        if kind == "data":
            ragged = ragged_value(value)
            if ragged is not None:
                self._write_ragged(name, ragged)
                return
            self._ragged_.pop(name, None)
        value = legacy_value(value)
        if kind == "frames":
            self._set_frames_(value)
        elif target == ("core", "id"):
            self.id = value
        elif kind == "core":
            self._store.write(name, value, core=True)
        else:
            # a field of the record was replaced as a whole by a write
            store = self._store
            if store.has_value(name, False):
                store.remove(name, False)
            location = "cell" if self._cell_data_ else None
            store.write(name, value, core=False, location=location)

    def _write_ragged(self, name: str, value: ak.Array) -> None:
        cls = type(self).__name__
        warn_change(
            f"The user field {name!r} of `{cls}` is ragged; fields hold regular "
            "arrays since 3.7, and ragged ones are not supported from 4.0",
            stacklevel=4,
        )
        store = self._store
        if store.n_items is None and type(self)._primary_ is None:
            store.n_items = len(value)
        if len(value) != len(self):
            raise ValueError(
                f"the field {name!r} has {len(value)} values, but there are "
                f"{len(self)} items"
            )
        if self._store.has_value(name, False):
            self._store.remove(name, False)
        self._ragged_[name] = value

    def _legacy_resolve(self, key: str) -> tuple[str, str]:
        target = self._legacy_target(key)
        return ("data", key) if target is None else target

    def _legacy_fields(self) -> list[str]:
        """The names of the fields that have a value, as in version 3.6."""
        return self._field_names(type(self)._internal_name)

    def _legacy_read(self, key: str) -> ndarray:
        target = self._legacy_resolve(key)
        if not self._has_target(target):
            # a name of `fields`, which are the names of the exports since 3.7
            target = self._export_target(key)
            if not self._has_target(target):
                raise KeyError(key)
        return self._read_target(target)

    def _legacy_write(self, key: str, value: Any) -> None:
        self._write_target(self._legacy_resolve(key), value)

    def _legacy_remove(self, key: str) -> None:
        target = self._legacy_resolve(key)
        if not self._has_target(target):
            raise KeyError(key)
        kind, name = target
        if kind == "frames":
            self._frames_ = None
        elif kind == "data" and name in self._ragged_:
            del self._ragged_[name]
        else:
            self._store.remove(name, kind == "core")

    def _take(self, indices: Any) -> dict[str, Any]:
        """
        Returns the fields of some items, by their names in the exports, as the `db`
        of a new holder.
        """
        result = {}
        for name in self._export_names():
            if self._export_target(name)[0] == "frames":
                result[name] = self._frames_.take(indices)
            else:
                result[name] = self._export_read(name)[indices]
        return result

    def _write_any(self, key: str, value: Any) -> None:
        """Writes a field given by an internal, a public or a plain name."""
        if key in type(self)._attr_map_:
            self._write_target(self._public_target(key), value)
        else:
            self._legacy_write(key, value)

    def _legacy_load(self, record: Any) -> None:
        """Replaces all fields with the ones of a record of version 3.6."""
        if record is None:
            columns = {}
        elif isinstance(record, FieldHolder):
            columns = {k: record._legacy_read(k) for k in record._legacy_fields()}
        elif isinstance(record, LegacyRecord):
            holder = record._holder
            columns = {k: holder._legacy_read(k) for k in holder._legacy_fields()}
        else:
            if isinstance(record, (ak.Array, ak.Record)):
                columns = {f: record[f] for f in record.fields}
            elif isinstance(record, Mapping):
                columns = dict(record)
            else:
                raise TypeError(
                    f"expected an Awkward array of records, got {type(record).__name__}"
                )
            # columns named as in the exports of 3.7, which have no internal names
            internal = type(self)._legacy_names()
            if not any(key in internal for key in columns):
                self._export_load(columns)
                return
        self.__dict__["_store"] = self._new_store()
        self.__dict__["_frames_"] = None
        self.__dict__["_ragged_"] = {}
        cls = type(self)
        # the ids are computed from the place of the block in a mesh
        columns.pop(cls._internal_name("core", "id"), None)
        columns.pop("id", None)
        primary = cls._primary_
        first = None if primary is None else cls._internal_name("core", primary)
        if first in columns:
            self._legacy_write(first, columns.pop(first))
        for key, value in columns.items():
            self._legacy_write(key, value)

    # --------------------------------------------------------------------------------
    # ids

    def _fields_changed_(self) -> None:
        """Drops the results the mesh cached from the fields."""
        owner = self.__dict__.get("_id_owner_")
        if owner is not None and owner() is not None:  # the data of a two-layer cell
            owner()._fields_changed_()
        container = self.__dict__.get("_container")
        if container is not None:
            container._clear_cache_()

    def _computed_id_(self) -> ndarray | None:
        """
        The global ids of the items, the offset of the block in its mesh plus the
        local indices, or None outside of a mesh.
        """
        owner = self.__dict__.get("_id_owner_")
        if owner is not None and owner() is not None:  # the data of a two-layer cell
            return owner()._computed_id_()
        container = self.__dict__.get("_container")
        if container is None:
            return None
        offset = container._id_offset_(self)
        if offset is None:
            return None
        return np.arange(offset, offset + len(self))

    def _set_id_(self, value: Any) -> None:
        """Stores ids given by the user, which take the place of computed ones."""
        self.core.set("id", value)
        self.__dict__["_id_set_"] = True

    # the frames of cell data, a `FrameStorage`
    _frames_: Any = None


def id_property(items: str) -> property:
    """
    Returns the property `id` of point or cell data: the global ids of the `items`,
    computed from the place of the block in its mesh.
    """

    def fget(self) -> ndarray | None:
        if self._store.has_value("id", True):
            return self.core.get("id")
        return self._computed_id_()

    def fset(self, value: Any) -> None:
        cls = type(self).__name__
        warn_change(
            f"Setting `{cls}.id` is deprecated; it is removed in 4.0, where the ids "
            f"are computed from the place of the block in its mesh. Keep a numbering "
            f"of your own in a user field, `data[...]`",
            DeprecationWarning,
            stacklevel=caller_stacklevel(),
        )
        self._set_id_(value)

    doc = (
        f"The global ids of the {items}: the number of {items} of the blocks before "
        "this one in the mesh, in tree order, plus the local indices. They are "
        "computed when read, and cached while the mesh is locked, so moving a block "
        "in the tree changes no stored data. None outside of a mesh."
    )
    return property(fget, fset, doc=doc)
