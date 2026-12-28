"""
Versioning and migrations of saved meshes.

The core fields of a saved mesh are recorded with their owner, the package that
declares them, and the schema version of that package (its ``__schema_version__``).
When a mesh is loaded, the version of every owning package in the file is compared
with the version installed:

============================================  ==============================  ========================
Situation                                     Default                         Option
============================================  ==============================  ========================
The versions match                            load                            –
The file is older, with migrations            migrate in memory               ``migrate=False`` raises
The file is older, without migrations         raise, naming the missing step  –
The file is newer than the installed version  keep the fields opaque, warn    ``on_newer="error"``
The owning package isn't installed            keep the fields opaque, warn    ``on_missing="error"``
============================================  ==============================  ========================

Opaque fields are kept as they are and saved again unchanged, so opening and saving
a file with an older or a smaller installation loses nothing. With
``resolve="base"``, the fields of every package but `sigmaepsilon.mesh` are opaque.

A package ships the migrations of the fields it owns. A migration works on the stored
representation of a block, a :class:`StoredBlock`, never on the classes, which keep
changing. It sees only the fields of its package:

>>> from sigmaepsilon.mesh.io.migrations import migration
>>> @migration(package="mypackage", from_version=2, to_version=3)
... def rename_density(block):
...     if "rho" in block.fields:
...         block.fields.rename("rho", "density")
...     return block

Migrations only go forward, and they run as a chain (2 → 3 → 4) when a mesh is
loaded. :func:`upgrade` rewrites a file with the installed versions. The migrations
of a package are registered when the module that defines them is imported: by the
package itself, or by the modules named by the entry points of
:mod:`~sigmaepsilon.mesh.data.registry`, which are read when a migration is missing.
"""

import copy
import importlib
import warnings
from collections.abc import Callable, Iterator, Mapping
from types import NoneType
from typing import Any, Literal

import numpy as np
from numpy import ndarray

from ..data.fields import FieldSpec
from ..data.registry import load_entry_points

__all__ = [
    "migration",
    "migrations",
    "StoredBlock",
    "StoredFields",
    "upgrade",
    "MeshPackageVersionError",
]

THIS_PACKAGE = "sigmaepsilon.mesh"

OnNewer = Literal["opaque", "error"]
OnMissing = Literal["opaque", "error"]

Migration = Callable[["StoredBlock"], "StoredBlock"]

# the migrations of every package: {package: {from_version: (to_version, function)}}
_migrations: dict[str, dict[int, tuple[int, Migration]]] = {}


class MeshPackageVersionError(ValueError):
    """
    Raised when the fields of a package in a file can't be loaded with the installed
    version of the package.
    """


def migration(
    package: str, from_version: int, to_version: int
) -> Callable[[Migration], Migration]:
    """
    Registers a function as the migration of the fields of `package` from one schema
    version to a later one. The function takes a :class:`StoredBlock` and returns it;
    it is called for every block of a file.

    Raises
    ------
    ValueError
        If `to_version` isn't greater than `from_version`, or the package has a
        migration from `from_version` already.
    """
    if not all(
        isinstance(v, int) and not isinstance(v, bool)
        for v in (from_version, to_version)
    ):
        raise TypeError("the schema versions of a migration must be integers")
    if to_version <= from_version:
        raise ValueError(
            f"migrations only go forward, got {from_version} → {to_version} for "
            f"{package!r}"
        )

    def register(function: Migration) -> Migration:
        steps = _migrations.setdefault(package, {})
        other = steps.get(from_version)
        if other is not None and other[1] is not function:
            same = (other[1].__module__, other[1].__qualname__) == (
                function.__module__,
                function.__qualname__,
            )
            if not same:
                raise ValueError(
                    f"{package!r} has a migration from schema version {from_version} "
                    f"already: {other[1].__module__}.{other[1].__qualname__}"
                )
        steps[from_version] = (to_version, function)
        return function

    return register


def migrations(package: str) -> dict[int, tuple[int, Migration]]:
    """The migrations of a package, by the version they start from."""
    return dict(_migrations.get(package, {}))


def _chain(
    package: str, start: int, end: int
) -> list[tuple[int, int, Migration]] | int:
    """The migrations from `start` to `end`, or the version where the chain stops."""
    steps = _migrations.get(package, {})
    chain, version = [], start
    while version < end:
        step = steps.get(version)
        if step is None or step[0] > end:
            return version
        chain.append((version, step[0], step[1]))
        version = step[0]
    return chain


def installed_version(package: str) -> int | NoneType:
    """
    The schema version of an installed package, its ``__schema_version__``, or None
    if it isn't installed or declares none.
    """
    try:
        module = importlib.import_module(package)
    except ImportError:
        return None
    version = getattr(module, "__schema_version__", None)
    if isinstance(version, int) and not isinstance(version, bool):
        return version
    return None


# ------------------------------------------------------------------------------------
# the stored representation


class StoredFields(Mapping):
    """
    The core fields of one package in the stored point or cell data of a block,
    read when they are used: a mapping of names to arrays, with methods to change
    them. Fields of other packages and user fields aren't visible.
    """

    def __init__(self, block: "StoredBlock", entry: dict | NoneType):
        self._block = block
        self._entry = entry

    def _fields(self) -> list[dict]:
        if self._entry is None:
            return []
        package = self._block.package
        return [f for f in self._entry["core"] if f["owner"]["package"] == package]

    def _field(self, name: str) -> dict:
        for field in self._fields():
            if field["name"] == name:
                return field
        raise KeyError(f"{self._block.package!r} has no stored field {name!r} here")

    def __getitem__(self, name: str) -> ndarray:
        return self._block._read(
            self._field(name)["array"]
        )  # pylint: disable=protected-access

    def __iter__(self) -> Iterator[str]:
        return iter([f["name"] for f in self._fields()])

    def __len__(self) -> int:
        return len(self._fields())

    def spec(self, name: str) -> dict:
        """The spec of a field, as stored: a dict of JSON values."""
        return copy.deepcopy(self._field(name)["spec"])

    def _check_free(self, name: str) -> NoneType:
        if any(f["name"] == name for f in self._entry["core"]):
            raise ValueError(
                f"the name {name!r} is the name of a stored core field already"
            )

    def rename(self, old: str, new: str) -> NoneType:
        """
        Renames a field. The new name can't be the name of another core field, of
        any package.
        """
        field = self._field(old)
        self._check_free(new)
        field["name"] = new

    def remove(self, name: str) -> NoneType:
        """Removes a field."""
        field = self._field(name)
        self._entry["core"].remove(field)

    def set(
        self, name: str, value: Any, spec: FieldSpec | Mapping | NoneType = None
    ) -> NoneType:
        """
        Sets the values of a field, and its spec if given. A new field needs a spec,
        which must be complete (``dtype`` and ``shape`` given).
        """
        if self._entry is None:
            raise KeyError(f"there is no stored data to set the field {name!r} in")
        if isinstance(spec, FieldSpec):
            spec = spec.model_dump(mode="json")
        elif spec is not None:
            spec = FieldSpec.model_validate(spec).model_dump(mode="json")
        key = self._block._write(np.asarray(value))  # pylint: disable=protected-access
        try:
            field = self._field(name)
        except KeyError:
            if spec is None:
                raise ValueError(f"the new field {name!r} needs a spec") from None
            self._check_free(name)
            owner = {
                "class": None,
                "package": self._block.package,
                "version": self._block.version,
            }
            field = {"name": name, "owner": owner}
            self._entry["core"].append(field)
        field["array"] = key
        if spec is not None:
            field["spec"] = spec


class StoredBlock:
    """
    The stored representation of a block, as a migration of one package sees it.

    Attributes
    ----------
    package: str
        The package whose fields are visible.
    version: int
        The schema version of the stored fields, the one the migration starts from.
    path: list
        The path of the block in the tree, ``[]`` for the root.
    container: list[str]
        The label of the class of the block and the labels of its bases.
    celltype: list[str] or None
        The label of the cell type and the labels of its bases, None without cells.
    config: dict
        The values set in the configuration of the block, which can be changed.
    fields: StoredFields
        The core fields of the package in the cell data.
    point_fields: StoredFields
        The core fields of the package in the point data.
    """

    def __init__(self, entry: dict, package: str, version: int, arrays):
        self._arrays = arrays
        self.package = package
        self.version = version
        self.path = list(entry["path"])
        self.container = list(entry["container"])
        cell = entry["cell"]
        self.celltype = None if cell is None else list(cell["celltype"])
        self.config = entry["config"]
        self.fields = StoredFields(self, cell)
        self.point_fields = StoredFields(self, entry["point"])

    def _read(self, key: str) -> ndarray:
        return self._arrays[key]

    def _write(self, value: ndarray) -> str:
        return self._arrays.add(value)

    def __repr__(self) -> str:
        return (
            f"StoredBlock(package={self.package!r}, version={self.version}, "
            f"path={self.path})"
        )


class _Arrays:
    """The arrays of a file, with the ones written by migrations on top."""

    def __init__(self, source):
        self._source = source
        self._new: dict[str, ndarray] = {}

    def __getitem__(self, key: str) -> ndarray:
        if key in self._new:
            return self._new[key]
        return self._source[key]

    def add(self, value: ndarray) -> str:
        key = f"migrated/{len(self._new)}"
        self._new[key] = value
        return key


# ------------------------------------------------------------------------------------
# the load policy


def _migrate(description: dict, arrays: _Arrays, package: str, start: int, end: int):
    chain = _chain(package, start, end)
    if isinstance(chain, int):
        load_entry_points()  # the migrations may be defined by an entry point
        chain = _chain(package, start, end)
    if isinstance(chain, int):
        raise MeshPackageVersionError(
            f"the fields of {package!r} are saved with schema version {start}, the "
            f"installed version is {end}, and there is no migration of {package!r} "
            f"from version {chain}"
        )
    for version, after, function in chain:
        for entry in description["blocks"]:
            block = StoredBlock(entry, package, version, arrays)
            result = function(block)
            if result is not block:
                raise TypeError(
                    f"the migration {function.__qualname__} of {package!r} must "
                    "return the block it is given"
                )
            for data in (entry["point"], entry["cell"]):
                for field in [] if data is None else data["core"]:
                    if field["owner"]["package"] == package:
                        field["owner"]["version"] = after
    description["schema_versions"][package] = end


def prepare(
    d: Mapping[str, Any],
    *,
    resolve: str = "saved",
    migrate: bool = True,
    on_newer: OnNewer = "opaque",
    on_missing: OnMissing = "opaque",
) -> tuple[dict[str, Any], frozenset[str]]:
    """
    Applies the load policy to a description and its arrays: migrates the fields of
    older versions in memory, and returns the result with the packages whose fields
    are kept opaque. The description given isn't changed.

    Raises
    ------
    MeshPackageVersionError
        If the fields of a package can't be loaded, see the table of the module.
    """
    if on_newer not in ("opaque", "error"):
        raise ValueError(f"on_newer must be 'opaque' or 'error', got {on_newer!r}")
    if on_missing not in ("opaque", "error"):
        raise ValueError(f"on_missing must be 'opaque' or 'error', got {on_missing!r}")
    description = copy.deepcopy(d["description"])
    arrays = _Arrays(d["arrays"])
    opaque = set()
    for package, saved in dict(description.get("schema_versions", {})).items():
        if resolve == "base" and package != THIS_PACKAGE:
            installed = None
            reason = "resolve='base' loads the classes of sigmaepsilon.mesh only"
        else:
            installed = installed_version(package)
            reason = "it isn't installed"
        if installed is None:
            if on_missing == "error" or package == THIS_PACKAGE:
                raise MeshPackageVersionError(
                    f"the file holds fields of {package!r}, but {reason}"
                )
            warnings.warn(
                f"The fields of {package!r} are kept as they are and saved again "
                f"unchanged: {reason}",
                UserWarning,
                stacklevel=4,
            )
            opaque.add(package)
        elif saved > installed:
            if on_newer == "error" or package == THIS_PACKAGE:
                raise MeshPackageVersionError(
                    f"the fields of {package!r} are saved with schema version "
                    f"{saved}, newer than the installed version {installed}; update "
                    f"{package!r}"
                )
            warnings.warn(
                f"The fields of {package!r} are saved with schema version {saved}, "
                f"newer than the installed version {installed}: they are kept as "
                "they are and saved again unchanged",
                UserWarning,
                stacklevel=4,
            )
            opaque.add(package)
        elif saved < installed:
            if not migrate:
                raise MeshPackageVersionError(
                    f"the fields of {package!r} are saved with schema version "
                    f"{saved}, the installed version is {installed}, and "
                    "migrate=False"
                )
            _migrate(description, arrays, package, saved, installed)
    return {"description": description, "arrays": arrays}, frozenset(opaque)


def array_keys(description: Mapping[str, Any]) -> list[str]:
    """The names of the arrays a description refers to."""
    keys = []
    for entry in description["blocks"]:
        for data in (entry["point"], entry["cell"]):
            if data is None:
                continue
            keys += [field["array"] for field in data["core"] + data["data"]]
            frames = data.get("frame") or data.get("frames") or {}
            keys += [frames[k] for k in ("axes", "index", "origo") if frames.get(k)]
    return keys


def upgrade(path, **options) -> NoneType:
    """
    Rewrites a file with the installed schema versions of the packages that own its
    fields, running the migrations of every package whose fields are older. Fields
    of packages that aren't installed, or are newer, are written back unchanged.

    The options are those of the format, as for
    :meth:`~sigmaepsilon.mesh.PolyData.save`.

    Raises
    ------
    MeshPackageVersionError
        If a migration is missing.
    """
    # pylint: disable=import-outside-toplevel
    from pathlib import Path

    from .backends import backend_for

    backend = backend_for(path)
    backend.check_available()

    def read(d):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            prepared, _ = prepare(d)
        description, source = prepared["description"], prepared["arrays"]
        # read whole, the file is replaced
        arrays = {key: np.asarray(source[key]) for key in array_keys(description)}
        return {"description": description, "arrays": arrays}

    d = backend.read(Path(path), read)
    backend.write(Path(path), d, **options)
