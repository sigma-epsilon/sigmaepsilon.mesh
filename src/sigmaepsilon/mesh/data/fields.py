"""
Specs of the fields of point and cell data, and the validation of their values.

A field is a set of values together with a :class:`FieldSpec`, which says what kind
of values they are, where they sit and what dtype and component shape they have.
Core fields and user fields follow the same rules:

- A field has exactly one spec, fixed once the field exists.
- Every write is validated against the spec: the item axes against the location,
  the dtype (safe casts only) and the component shape.
- A value with only the component axes is uniform: it stands in for every item.

This module knows nothing about the classes that hold the fields. What a value is
checked against, the number of points or cells and the nodes of the cell type, is
given as a :class:`FieldHost`.
"""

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
