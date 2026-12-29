"""
Specs of the fields of point and cell data, and the validation of their values.

A field is a set of values together with a :class:`FieldSpec`, which says what kind
of values they are, where they sit and what dtype and component shape they have.
Core fields and user fields follow the same rules:

- A field has exactly one spec, fixed once the field exists. For a core field, the
  parts its declared spec leaves open (the dtype, the component shape) follow the
  values: a write that doesn't fit them fixes them again, within the declared spec.
- Every write is validated against the spec: the item axes against the location,
  the dtype (safe casts only) and the component shape.
- A value with only the component axes is uniform: it stands in for every item.

This module knows nothing about the classes that hold the fields. What a value is
checked against, the number of points or cells and the nodes of the cell type, is
given as a :class:`FieldHost`.

The values of a data holder (point or cell data) are kept in a :class:`FieldStore`.
Its fields are reached through two views with the same access API, :class:`Fields`:
:class:`CoreFields` over the fields that the class declares, and :class:`UserFields`,
a mutable mapping over all the others.
"""

from collections.abc import Callable, Iterable, Iterator, Mapping, MutableMapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy import ndarray
from pydantic import BaseModel, ConfigDict, field_validator, model_validator
from sigmaepsilon.math.linalg.meta import FrameLike, TensorLike

__all__ = [
    "FieldSpec",
    "FieldHost",
    "infer_spec",
    "complete_spec",
    "validate_value",
    "item_shape",
    "FieldStore",
    "Fields",
    "CoreFields",
    "UserFields",
]

Kind = Literal["scalar", "array"]
Location = Literal["cell", "node", "master"]


class FieldSpec(BaseModel):
    """
    The spec of a field: what its values are and where they sit.

    Parameters
    ----------
    kind: str
        ``"scalar"`` for one number per item, ``"array"`` for a regular block of
        numbers per item, whose shape is `shape`.
    location: str, Optional
        Where the values of a field of cell data sit: ``"cell"`` (one value per
        cell), ``"node"`` (one value per node of each cell, in the node order of the
        cell type) or ``"master"`` (one value per sample point of each cell, given
        in master coordinates with `at`). None for point data, whose fields have one
        value per point. Default is None.
    at: list[list[float]], Optional
        The master coordinates of the sample points of a ``"master"`` field, an
        ``(nS, dim)`` array in the reference domain of the cell type. Fixed by the
        first write when omitted. Default is None.
    dtype: str, Optional
        The dtype of the values, fixed by the first write when omitted. Writes are
        cast to it, but only if the cast is safe. Default is None.
    shape: tuple[int, ...], Optional
        The component axes of an ``"array"`` field, fixed by the first write when
        omitted. Always ``()`` for a ``"scalar"`` field. Default is None.
    default: Any, Optional
        A default value. Default is None.
    persist: bool, Optional
        False for values that are kept in the session but never saved. Default is
        True.

    Examples
    --------
    >>> from sigmaepsilon.mesh.data.fields import FieldSpec
    >>> spec = FieldSpec(kind="array", location="cell", shape=(3,), dtype="float64")
    >>> FieldSpec.model_validate_json(spec.model_dump_json()) == spec
    True
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Kind
    location: Location | None = None
    at: list[list[float]] | None = None
    dtype: str | None = None
    shape: tuple[int, ...] | None = None
    default: Any = None
    persist: bool = True

    @field_validator("at", mode="before")
    @classmethod
    def _at_from_array(cls, value: Any) -> Any:
        if value is None:
            return None
        at = np.asarray(value, dtype=float)
        if at.ndim != 2 or at.shape[0] == 0 or at.shape[1] == 0:
            raise ValueError(
                "`at` must hold the master coordinates of one or more points, "
                f"as an (nS, dim) array, got shape {at.shape}"
            )
        return at.tolist()

    @field_validator("dtype", mode="before")
    @classmethod
    def _dtype_name(cls, value: Any) -> Any:
        if value is None:
            return None
        dtype = np.dtype(value)
        try:
            _check_dtype(dtype)
        except TypeError as error:
            raise ValueError(str(error)) from None  # reported as a ValidationError
        return dtype.name

    @field_validator("shape", mode="before")
    @classmethod
    def _shape_tuple(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, (int, np.integer)):
            value = (value,)
        shape = tuple(int(n) for n in value)
        if any(n < 1 for n in shape):
            raise ValueError(f"the component axes must be positive, got {shape}")
        return shape

    @model_validator(mode="before")
    @classmethod
    def _scalar_shape(cls, data: Any) -> Any:
        # a scalar has no component axes, so its shape is known from the start
        if isinstance(data, dict) and data.get("kind") == "scalar":
            if data.get("shape") is None:
                data = {**data, "shape": ()}
        return data

    @model_validator(mode="after")
    def _check(self) -> "FieldSpec":
        if self.kind == "scalar":
            if self.shape != ():
                raise ValueError(
                    f"a scalar field has no component axes, got shape {self.shape}"
                )
        elif self.shape == ():
            raise ValueError("an array field needs at least one component axis")
        if self.at is not None and self.location != "master":
            raise ValueError('`at` is only for fields with location="master"')
        return self

    @property
    def complete(self) -> bool:
        """True if the spec fixes everything a value is validated against."""
        missing_at = self.location == "master" and self.at is None
        return not (self.dtype is None or self.shape is None or missing_at)


@dataclass(frozen=True)
class FieldHost:
    """
    What the values of a field are validated against: the point or cell data that
    holds the field.

    Parameters
    ----------
    n_items: int
        The number of points of point data, or the number of cells of cell data.
    cell_data: bool
        True for cell data, False for point data.
    nodes_per_cell: int, Optional
        The number of nodes of the cell type, for ``"node"`` fields. Default is None.
    master_dim: int, Optional
        The number of master coordinates of the cell type, to check the points of
        ``"master"`` fields. Default is None.
    """

    n_items: int
    cell_data: bool
    nodes_per_cell: int | None = None
    master_dim: int | None = None

    def check_location(self, location: str | None) -> None:
        """Raises `ValueError` if a field can't have this location here."""
        if not self.cell_data and location is not None:
            raise ValueError(
                f"point data has no locations, got location={location!r}: a field of "
                "point data has one value per point"
            )
        if self.cell_data and location is None:
            raise ValueError("a field of cell data needs a location")
        if location == "node" and self.nodes_per_cell is None:
            raise ValueError('the number of nodes is needed for location="node"')


def item_shape(spec: FieldSpec, host: FieldHost) -> tuple[int, ...]:
    """
    Returns the item axes of the values of a field: ``(n_items,)`` for point data and
    ``"cell"`` fields, and ``(n_items, n)`` for ``"node"`` and ``"master"`` fields,
    with the nodes of the cell type or the sample points of `at`.
    """
    host.check_location(spec.location)
    if spec.location == "node":
        return (host.n_items, host.nodes_per_cell)
    if spec.location == "master":
        if spec.at is None:
            raise ValueError('a field with location="master" needs the points `at`')
        return (host.n_items, len(spec.at))
    return (host.n_items,)


def _check_dtype(dtype: np.dtype) -> None:
    if dtype.kind not in "biufc":
        raise TypeError(
            f"fields hold numbers or booleans, got dtype {dtype} "
            "(strings and objects are not supported)"
        )


def _as_array(value: Any) -> ndarray:
    if isinstance(value, (TensorLike, FrameLike)):
        raise TypeError(
            f"{type(value).__name__} can't be stored in a field: there are no vector "
            "or tensor fields yet, and frames are not fields. Store the components "
            "as a plain array if their frame is a convention of your code."
        )
    array = np.asarray(value)
    _check_dtype(array.dtype)
    return array


def _check_at(at: Any, host: FieldHost) -> list[list[float]]:
    at = np.asarray(at, dtype=float)
    if at.ndim != 2:
        raise ValueError(f"`at` must be an (nS, dim) array, got shape {at.shape}")
    if host.master_dim is not None and at.shape[1] != host.master_dim:
        raise ValueError(
            f"`at` must have {host.master_dim} master coordinates per point, "
            f"got {at.shape[1]}"
        )
    return at.tolist()


def infer_spec(
    value: Any,
    host: FieldHost,
    *,
    location: Location | None = None,
    at: Any = None,
) -> FieldSpec:
    """
    Returns the narrowest spec that fits the first value of a field.

    The kind is ``"scalar"`` for one value per item and ``"array"`` otherwise, the
    location ``"cell"`` on cell data unless `location` says otherwise, and the dtype
    and the component shape are those of the value. A value without the item axes is
    taken as uniform only if it is a single number; for a uniform array, give the spec
    explicitly, because the shape alone doesn't say which axes are items.

    Parameters
    ----------
    value: ArrayLike
        The first value of the field.
    host: :class:`FieldHost`
        The point or cell data that holds the field.
    location: str, Optional
        The location of a field of cell data. Default is ``"cell"`` for cell data.
    at: ArrayLike, Optional
        The master coordinates of the sample points, with ``location="master"``.

    Raises
    ------
    ValueError
        If the value fits no spec on this host.
    TypeError
        If the value is a vector, tensor or frame of `sigmaepsilon.math`, or not
        numeric.
    """
    array = _as_array(value)
    if host.cell_data and location is None:
        location = "cell"
    host.check_location(location)
    if location == "master":
        if at is None:
            raise ValueError('a field with location="master" needs the points `at`')
        at = _check_at(at, host)
    elif at is not None:
        raise ValueError('`at` is only for fields with location="master"')

    probe = FieldSpec(kind="scalar", location=location, at=at)
    items = item_shape(probe, host)
    k = len(items)
    if array.shape[:k] == items:
        components = array.shape[k:]
    elif array.ndim == 0:
        components = ()
    else:
        raise ValueError(
            f"a value of shape {array.shape} has neither the item axes {items} nor "
            "is it a single number; give the spec with `spec=` for a uniform array"
        )
    kind = "scalar" if components == () else "array"
    return FieldSpec(
        kind=kind,
        location=location,
        at=at,
        dtype=array.dtype.name,
        shape=components,
    )


def complete_spec(
    spec: FieldSpec, value: Any, host: FieldHost, *, at: Any = None
) -> FieldSpec:
    """
    Returns the spec with the parts it leaves open fixed by the first value: the
    dtype, the component shape of an ``"array"`` field and the points of a
    ``"master"`` field (from `at`).
    """
    update = {}
    if spec.location == "master" and spec.at is None:
        if at is None:
            raise ValueError('a field with location="master" needs the points `at`')
        update["at"] = _check_at(at, host)
    elif at is not None:
        if spec.location != "master":
            raise ValueError('`at` is only for fields with location="master"')
        if not np.allclose(_check_at(at, host), spec.at):
            raise ValueError("`at` differs from the points of the spec")
    if spec.dtype is None or spec.shape is None:
        array = _as_array(value)
        probe = spec.model_copy(update=update)
        items = item_shape(probe, host)
        if spec.dtype is None:
            update["dtype"] = array.dtype.name
        if spec.shape is None:
            k = len(items)
            if array.shape[:k] != items:
                raise ValueError(
                    f"the first value of an array field without a shape must have "
                    f"the item axes {items}, got shape {array.shape}"
                )
            update["shape"] = array.shape[k:]
    if not update:
        return spec
    return FieldSpec.model_validate({**spec.model_dump(), **update})


def validate_value(
    value: Any, spec: FieldSpec, host: FieldHost
) -> tuple[ndarray, bool]:
    """
    Validates a value against the spec of its field and returns it as an array in
    the dtype of the spec, together with True if the value is uniform.

    A value with only the component axes is uniform; one with the item axes followed
    by the component axes has one value per item. Anything else raises.

    Raises
    ------
    ValueError
        If the axes of the value fit neither form, or the spec is not complete.
    TypeError
        If the value can't be cast safely to the dtype of the spec, or is a vector,
        tensor or frame of `sigmaepsilon.math`.
    """
    if not spec.complete:
        raise ValueError(f"the spec is not complete: {spec!r}")
    array = _as_array(value)
    items = item_shape(spec, host)
    components = spec.shape
    if array.shape == components:
        uniform = True
    elif array.shape == items + components:
        uniform = False
    else:
        what = "a single value" if spec.kind == "scalar" else f"shape {components}"
        raise ValueError(
            f"expected a value of shape {items + components}, or {what} for every "
            f"item, got shape {array.shape}"
        )
    dtype = np.dtype(spec.dtype)
    if array.dtype != dtype:
        if not np.can_cast(array.dtype, dtype, casting="safe"):
            raise TypeError(
                f"can't store {array.dtype} values in a {dtype} field without "
                "losing information"
            )
        array = array.astype(dtype)
    return array, uniform


class FieldStore:
    """
    The private storage of the fields of a data holder: their values, NumPy arrays or
    single uniform values, and their specs.

    Core fields and user fields are kept apart, so a user field can have the name of
    a core field. The values are kept as they are written, so a field shares memory
    with the array it was set from if no cast was needed. The specs of the core fields
    come from the class; the store keeps the spec of every field that has a value,
    with the parts fixed by its first write.

    Parameters
    ----------
    host: Callable[[], FieldHost]
        Returns what the values are validated against. It is called on every write
        and every expanded read, so it always reflects the current number of items.
    core: Mapping[str, FieldSpec], Optional
        The specs of the core fields, by name. Default is no core fields.
    primary: str, Optional
        The core field whose first write fixes the number of items, such as the
        coordinates of points. Without one, the first write of a value with one entry
        per item fixes it. Default is None.
    computed: Iterable[str], Optional
        Core fields whose values the holder computes, such as the ids. They are
        declared, so they are exported, but a write raises `AttributeError`.
        Default is none.

    Attributes
    ----------
    n_items: int or None
        The number of items, None until it is fixed by a write. The host should
        report it.
    on_change: Callable[[], None] or None
        Called after a field is written or removed, so that results derived from
        the fields can be dropped. Default is None.
    """

    __slots__ = (
        "_host",
        "_declared",
        "_values",
        "_specs",
        "_primary",
        "_computed",
        "n_items",
        "on_change",
    )

    def __init__(
        self,
        host: Callable[[], FieldHost],
        core: Mapping[str, FieldSpec] | None = None,
        *,
        primary: str | None = None,
        computed: Iterable[str] = (),
    ):
        self._host = host
        self._primary = primary
        self._computed: frozenset[str] = frozenset(computed)
        self.n_items: int | None = None
        self.on_change: Callable[[], None] | None = None
        self._declared: dict[str, FieldSpec] = dict(core or {})
        # keyed by (core, name): core fields and user fields are separate namespaces
        self._values: dict[tuple[bool, str], ndarray] = {}
        self._specs: dict[tuple[bool, str], FieldSpec] = {}

    @property
    def primary(self) -> str | None:
        """The core field whose first write fixes the number of items."""
        return self._primary

    @property
    def host(self) -> FieldHost:
        """What the values are validated against."""
        return self._host()

    @property
    def core(self) -> "CoreFields":
        """The view over the core fields."""
        return CoreFields(self)

    @property
    def data(self) -> "UserFields":
        """The view over the user fields."""
        return UserFields(self)

    def is_declared(self, name: str) -> bool:
        """True if `name` is a core field."""
        return name in self._declared

    def has_value(self, name: str, core: bool) -> bool:
        """True if the field has a value."""
        return (core, name) in self._values

    def is_uniform(self, name: str, core: bool) -> bool:
        """True if the field holds a single value that stands in for every item."""
        key = (core, name)
        return self._values[key].shape == self._specs[key].shape

    def spec(self, name: str, core: bool) -> FieldSpec:
        """The spec of a field: fixed by its first write, or the declared one."""
        key = (core, name)
        if key in self._specs:
            return self._specs[key]
        if core and name in self._declared:
            return self._declared[name]
        raise KeyError(name)

    def keys(self) -> list[tuple[bool, str]]:
        """
        The fields that have a value, as ``(core, name)`` pairs, in order of their
        first write.
        """
        return list(self._values)

    def names(self, core: bool) -> list[str]:
        """The names of the core or the user fields that have a value."""
        return [n for c, n in self._values if c == core]

    def write(
        self,
        name: str,
        value: Any,
        *,
        core: bool,
        spec: FieldSpec | None = None,
        location: Location | None = None,
        at: Any = None,
    ) -> None:
        """
        Writes a field. The first write of a field fixes its spec: the declared spec
        of a core field, `spec` or the inferred spec of a user field, completed by the
        value. Later writes are validated against it. A later write of a core field
        that doesn't fit it completes the declared spec again, so the parts that the
        declaration leaves open can change; the primary field keeps its spec.
        """
        if core and name in self._computed:
            raise AttributeError(
                f"the core field {name!r} is computed, it can't be set"
            )
        if self.n_items is None:
            self._fix_items(name, value, core)
        host = self.host
        key = (core, name)
        current = self._specs.get(key)
        if current is None:
            if core:
                if name not in self._declared:
                    raise KeyError(f"{name!r} is not a core field")
                current = complete_spec(self._declared[name], value, host, at=at)
            else:
                current = self._first_spec(value, host, spec, location, at)
        else:
            self._check_options(name, current, spec, location, at)
        try:
            array, _ = validate_value(value, current, host)
        except (TypeError, ValueError):
            current = self._refit(name, value, current, core, at)
            if current is None:
                raise
            array, _ = validate_value(value, current, host)
        self._values[key] = array
        self._specs[key] = current
        if self.on_change is not None:
            self.on_change()

    def _refit(
        self, name: str, value: Any, current: FieldSpec, core: bool, at: Any
    ) -> FieldSpec | None:
        """
        The spec of a core field completed again by a value that doesn't fit the
        spec of its first write, or None if the declared spec leaves nothing open
        that would change it.
        """
        if not core or name == self._primary:
            return None
        try:
            spec = complete_spec(self._declared[name], value, self.host, at=at)
        except (TypeError, ValueError):
            return None
        return None if spec == current else spec

    def _fix_items(self, name: str, value: Any, core: bool) -> None:
        if self._primary is not None and not (core and name == self._primary):
            return  # only uniform values fit until the primary field is set
        if isinstance(value, (TensorLike, FrameLike)):
            return  # rejected by the validation
        shape = np.shape(value)
        if len(shape) > 0:
            self.n_items = shape[0]

    @staticmethod
    def _first_spec(value, host, spec, location, at) -> FieldSpec:
        if spec is None:
            return infer_spec(value, host, location=location, at=at)
        if location is not None and location != spec.location:
            raise ValueError(
                f"location={location!r} differs from the location of the spec, "
                f"{spec.location!r}"
            )
        if host.cell_data and spec.location is None:
            spec = spec.model_copy(update={"location": "cell"})
        return complete_spec(spec, value, host, at=at)

    @staticmethod
    def _check_options(name, current, spec, location, at) -> None:
        if spec is not None and spec != current:
            raise ValueError(
                f"the field {name!r} has a spec already; remove the field to give it "
                "another one"
            )
        if location is not None and location != current.location:
            raise ValueError(
                f"the field {name!r} has location {current.location!r}, "
                f"not {location!r}"
            )
        if at is not None and not np.allclose(np.asarray(at, dtype=float), current.at):
            raise ValueError(f"`at` differs from the points of the field {name!r}")

    def read(
        self, name: str, core: bool, *, resolve: bool = True, copy: bool = False
    ) -> ndarray:
        """
        Reads a field that has a value. A uniform value is expanded to every item if
        `resolve` is True, as a read-only view that takes no memory of its own. The
        result shares memory with the storage unless `copy` is True.
        """
        key = (core, name)
        value = self._values[key]
        if resolve and self.is_uniform(name, core):
            items = item_shape(self._specs[key], self.host)
            value = np.broadcast_to(value, items + value.shape)
        return np.array(value) if copy else value

    def remove(self, name: str, core: bool) -> None:
        """Removes the value and the spec of a field."""
        del self._values[(core, name)]
        del self._specs[(core, name)]
        if self.on_change is not None:
            self.on_change()

    def copy(self, host: Callable[[], FieldHost] | None = None) -> "FieldStore":
        """
        Returns a shallow copy: the fields of the copy can be set and removed
        independently, but their values are the same arrays.
        """
        host = self._host if host is None else host
        result = FieldStore(
            host, self._declared, primary=self._primary, computed=self._computed
        )
        result.n_items = self.n_items
        result._values = dict(self._values)
        result._specs = dict(self._specs)
        return result

    def __getstate__(self) -> dict:
        # the host is a callable of the holder, it is set again by the holder
        return {
            "core": self._declared,
            "values": self._values,
            "specs": self._specs,
            "primary": self._primary,
            "computed": self._computed,
            "n_items": self.n_items,
        }

    def __setstate__(self, state: dict) -> None:
        self._host = None
        self.on_change = None
        self._primary = state["primary"]
        self._computed = frozenset(state.get("computed", ()))
        self.n_items = state["n_items"]
        self._declared = state["core"]
        self._values = state["values"]
        self._specs = state["specs"]


class Fields(Mapping):
    """
    The access API shared by the core fields and the user fields of point and cell
    data. Reads return `ndarray`; every write is validated against the spec of the
    field.
    """

    __slots__ = ("_store",)
    _core: bool = False

    def __init__(self, store: FieldStore):
        self._store = store

    def _check_name(self, name: str) -> None:
        if not isinstance(name, str):
            raise TypeError(f"field names are strings, got {type(name).__name__}")

    def __getitem__(self, name: str) -> ndarray:
        self._check_name(name)
        if not self._store.has_value(name, self._core):
            raise KeyError(name)
        return self._store.read(name, self._core)

    def __iter__(self) -> Iterator[str]:
        return iter(self._store.names(self._core))

    def __len__(self) -> int:
        return len(self._store.names(self._core))

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and self._store.has_value(name, self._core)

    def spec(self, name: str) -> FieldSpec:
        """Returns the spec of a field."""
        self._check_name(name)
        return self._store.spec(name, self._core)

    def get(
        self,
        name: str,
        default: Any = None,
        *,
        resolve: bool = True,
        copy: bool = False,
    ) -> ndarray | Any:
        """
        Returns the values of a field, or `default` if it has none.

        Parameters
        ----------
        name: str
            The name of the field.
        default: Any, Optional
            What to return if the field has no value. Default is None.
        resolve: bool, Optional
            If True, a uniform value is expanded to every item, as a read-only view.
            If False, it is returned as it is stored. Default is True.
        copy: bool, Optional
            If True, a copy is returned, otherwise an array that shares memory with
            the storage. Default is False.
        """
        self._check_name(name)
        if not self._store.has_value(name, self._core):
            return default
        return self._store.read(name, self._core, resolve=resolve, copy=copy)

    def set(self, name: str, value: Any) -> None:
        """
        Sets the values of a field, validated against its spec. A value with only the
        component axes is uniform.
        """
        self._check_name(name)
        self._store.write(name, value, core=self._core)

    def is_uniform(self, name: str) -> bool:
        """True if the field holds a single value that stands in for every item."""
        self._check_name(name)
        if not self._store.has_value(name, self._core):
            raise KeyError(name)
        return self._store.is_uniform(name, self._core)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({list(self)})"


class CoreFields(Fields):
    """
    The view over the core fields of a data holder, the fields its class declares.
    Names the class doesn't declare raise `KeyError`. A declared field without a
    value reads as None. Deleting a core field removes its value and the spec its
    first write fixed, so that the next write can give it another shape; the field
    stays declared.

    Examples
    --------
    >>> import numpy as np
    >>> from sigmaepsilon.mesh import PointData
    >>> pd = PointData(x=np.zeros((3, 3)), activity=np.ones(3, dtype=bool))
    >>> del pd.core["activity"]
    >>> pd.core["activity"] is None, "activity" in PointData.Schema.fields()
    (True, True)
    """

    __slots__ = ()
    _core = True

    def _check_name(self, name: str) -> None:
        super()._check_name(name)
        if not self._store.is_declared(name):
            raise KeyError(f"{name!r} is not a core field")

    def __getitem__(self, name: str) -> ndarray | None:
        return self.get(name)

    def __delitem__(self, name: str) -> None:
        self._check_name(name)
        if name == self._store.primary:
            raise ValueError(
                f"{name!r} is the primary field, which fixes the number of items; it "
                "can't be deleted"
            )
        if not self._store.has_value(name, True):
            raise KeyError(f"the core field {name!r} has no value")
        self._store.remove(name, True)


class UserFields(Fields, MutableMapping):
    """
    The view over the user fields of a data holder: a mutable mapping with no naming
    rules, separate from the core fields, so it can also hold a field with the name
    of a core field. The first write of a name creates the field and fixes its spec,
    given with `spec` or inferred from the value; every later write is validated
    against it.
    """

    __slots__ = ()
    _core = False

    def set(
        self,
        name: str,
        value: Any,
        *,
        spec: FieldSpec | None = None,
        location: Location | None = None,
        at: Any = None,
    ) -> None:
        """
        Sets the values of a user field.

        Parameters
        ----------
        name: str
            The name of the field.
        value: ArrayLike
            The values. A value with only the component axes is uniform.
        spec: :class:`FieldSpec`, Optional
            The spec of the field, on the first write only. Inferred from the value
            when omitted.
        location: str, Optional
            The location of a field of cell data, a shortcut for a part of an inferred
            spec. Default is ``"cell"``.
        at: ArrayLike, Optional
            The master coordinates of the sample points, with ``location="master"``.
        """
        self._check_name(name)
        self._store.write(name, value, core=False, spec=spec, location=location, at=at)

    def __setitem__(self, name: str, value: Any) -> None:
        self.set(name, value)

    def __delitem__(self, name: str) -> None:
        self._check_name(name)
        if not self._store.has_value(name, False):
            raise KeyError(name)
        self._store.remove(name, False)
