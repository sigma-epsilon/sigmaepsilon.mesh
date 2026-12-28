"""
The format-neutral description of a mesh, the base of the file formats.

:func:`to_dict` turns a mesh into a description, a dict of JSON values, and the
arrays it refers to by name; :func:`from_dict` builds the mesh again. The description
holds

- the format marker ``"sigmaepsilon.mesh"``, the format version and the versions of
  the packages involved,
- the merged schema of every data class, with the owner of each core field, and the
  schema version of each owning package,
- the blocks in tree order, each with its path, the label of its class and of the
  bases of that class, and its configuration (the values set on the block only),
- per block, its point data and its cell data: the fields, core and user alike, each
  with its spec, the cell type label and the labels of its bases, and the frames in
  the form they are stored in.

Fields whose spec says ``persist=False`` aren't saved.

On load, every block and every cell block gets the class it was saved with. A label
that isn't registered is looked up through the entry points of
:mod:`~sigmaepsilon.mesh.data.registry`, then along the labels of the bases, with a
warning; the labels of the file are kept and written back on save. Core fields that
the class reached that way doesn't declare are kept opaque: unchanged, and written
back on save.

Examples
--------
>>> import numpy as np
>>> from sigmaepsilon.mesh import PolyData, PointData, CartesianFrame, grid
>>> from sigmaepsilon.mesh.cells import H8
>>> coords, topology = grid(size=(1, 1, 1), shape=(2, 2, 2), eshape="H8")
>>> frame = CartesianFrame(dim=3)
>>> mesh = PolyData(pointdata=PointData(x=coords, frame=frame))
>>> mesh["A", "Part1"] = PolyData(celldata=H8(topology=topology, frames=frame))
>>> mesh["A", "Part1"].celldata.data["temperature"] = np.full(len(topology), 20.0)
>>> d = mesh.to_dict()
>>> d["description"]["format"]
'sigmaepsilon.mesh'
>>> [block["path"] for block in d["description"]["blocks"]]
[[], ['A'], ['A', 'Part1']]
>>> loaded = PolyData.from_dict(d)
>>> type(loaded["A", "Part1"].celldata).__name__
'H8'
>>> loaded["A", "Part1"].celldata.data.spec("temperature").dtype
'float64'
"""

# the description reads and builds the internals of the data classes of the package
# pylint: disable=protected-access

import json
import warnings
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, version
from types import NoneType
from typing import Any, Literal
from urllib.parse import quote

import numpy as np
from numpy import ndarray
from sigmaepsilon.math.linalg import ReferenceFrame
from sigmaepsilon.math.linalg.frame import CartesianFrame as LinalgCartesianFrame
from sigmaepsilon.math.linalg.frame import RectangularFrame

from ..data.celldata import CellData
from ..data.fields import FieldSpec, FieldStore
from ..data.frames import FrameStorage
from ..data.pointdata import PointData
from ..data.polydata import PolyData
from ..data.registry import celltypes, containers, label_chain
from ..space import CartesianFrame
from .migrations import prepare

__all__ = ["to_dict", "from_dict", "check_format", "FORMAT", "FORMAT_VERSION"]

# the format marker of every description and every file
FORMAT = "sigmaepsilon.mesh"
# the version of the layout of the description, raised when the layout changes
FORMAT_VERSION = 1

Resolve = Literal["saved", "base"]

# the frame classes a file can name, by qualified name
_FRAME_CLASSES: dict[str, type] = {
    f"{c.__module__}.{c.__qualname__}": c
    for c in (CartesianFrame, LinalgCartesianFrame, RectangularFrame, ReferenceFrame)
}


def _qualname(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _package_version(package: str) -> str | NoneType:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


# ------------------------------------------------------------------------------------
# saving


class _Writer:
    """Collects the description and the arrays of a mesh."""

    def __init__(self) -> None:
        self.arrays: dict[str, ndarray] = {}
        self.schemas: dict[str, dict] = {}
        self.versions: dict[str, int] = {}

    def array(self, key: str, value: Any) -> str:
        value = np.asarray(value)  # `ascontiguousarray` would make 0-d arrays 1-d
        if not value.flags.c_contiguous:
            value = value.copy(order="C")
        self.arrays[key] = value
        return key

    def schema(self, cls: type) -> str:
        """Adds the merged schema of a data class and returns its key."""
        key = _qualname(cls)
        if key not in self.schemas:
            self.schemas[key] = cls.Schema.to_dict()
        return key

    def owner(self, owner: dict) -> dict:
        package, schema_version = owner["package"], owner["version"]
        known = self.versions.setdefault(package, schema_version)
        if known != schema_version:
            raise ValueError(
                f"the fields of {package!r} have schema versions {known} and "
                f"{schema_version} in one mesh"
            )
        return owner

    def fields(self, holder: Any, prefix: str) -> dict[str, list]:
        store: FieldStore = holder._store
        ragged = getattr(holder, "_ragged_", None)
        if ragged:
            raise TypeError(
                f"the user fields {sorted(ragged)} of {type(holder).__name__} are "
                "ragged, which can't be saved; fields hold regular arrays"
            )
        schema = type(holder).Schema
        core, data = [], []
        for is_core, name in store.keys():
            spec = store.spec(name, is_core)
            if not spec.persist or (is_core and name == "id"):
                # ids are computed from the place of the block, set ones are removed
                # in 4.0
                continue
            kind = "core" if is_core else "data"
            entry = {
                "name": name,
                "spec": spec.model_dump(mode="json"),
                "array": self.array(
                    f"{prefix}/{kind}/{quote(name, safe='')}",
                    store.read(name, is_core, resolve=False),
                ),
            }
            if is_core:
                entry["owner"] = self.owner(schema.owner(name).to_dict())
                core.append(entry)
            else:
                data.append(entry)
        for name, opaque in holder.__dict__.get("_opaque_", {}).items():
            core.append(
                {
                    "name": name,
                    "spec": opaque["spec"],
                    "owner": self.owner(opaque["owner"]),
                    "array": self.array(
                        f"{prefix}/core/{quote(name, safe='')}", opaque["value"]
                    ),
                }
            )
        return {"core": core, "data": data}

    def frame(self, frame: ReferenceFrame | NoneType, prefix: str) -> dict | NoneType:
        if frame is None:
            return None
        origo = getattr(frame, "_origo", None)
        name = getattr(frame, "_name", None)
        return {
            "class": [
                _qualname(c)
                for c in type(frame).__mro__
                if issubclass(c, ReferenceFrame)
            ],
            "name": name if isinstance(name, str) else None,
            "axes": self.array(f"{prefix}/frame/axes", frame.axes),
            "origo": (
                None
                if origo is None
                else self.array(f"{prefix}/frame/origo", np.asarray(origo))
            ),
        }

    def pointdata(self, pd: PointData, prefix: str) -> dict:
        return {
            "class": _qualname(type(pd)),
            "schema": self.schema(type(pd)),
            "n": len(pd),
            "frame": self.frame(pd.__dict__.get("_frame"), prefix),
            **self.fields(pd, prefix),
        }

    def celldata(self, cd: CellData, prefix: str) -> dict:
        labels = _labels(cd, label_chain(type(cd)), "cell type")
        storage: FrameStorage | NoneType = cd.__dict__.get("_frames_")
        frames = None
        if storage is not None:
            frames = {
                "form": storage.form,
                "axes": self.array(f"{prefix}/frames/axes", storage.axes),
                "index": (
                    None
                    if storage.index is None
                    else self.array(f"{prefix}/frames/index", storage.index)
                ),
            }
        return {
            "celltype": labels,
            "schema": self.schema(type(cd)),
            "n": len(cd),
            "frames": frames,
            **self.fields(cd, prefix),
        }


def _labels(obj: Any, chain: list[str], kind: str) -> list[str]:
    """
    The labels to save for an object: the ones it was loaded with if its class was
    reached along them, otherwise those of its class.
    """
    saved = obj.__dict__.get("_saved_labels_")
    if saved is not None and saved[1] is type(obj):
        return list(saved[0])
    if not chain:
        raise TypeError(
            f"{_qualname(type(obj))} has no label, so it can't be saved: a {kind} is "
            "saved by its label, give the class one"
        )
    return chain


def _json_key(key: Any, block: PolyData) -> str | int:
    if isinstance(key, bool) or not isinstance(key, (str, int)):
        raise TypeError(
            f"the key {key!r} of the block {block.address} can't be saved: the keys "
            "of saved blocks are strings or integers"
        )
    return key


def _config(block: PolyData) -> dict:
    values = block.config.local_values()
    try:
        json.dumps(values)
    except (TypeError, ValueError) as e:
        raise TypeError(
            f"the configuration of the block {block.address} can't be saved, its "
            f"values must be JSON values: {e}"
        ) from e
    return values


def _check_points(mesh: PolyData) -> NoneType:
    """Raises if cells of the subtree refer to points outside of it."""
    if mesh.is_root() or mesh.pointdata is not None:
        return
    for block in mesh.cellblocks(inclusive=True):
        source = block.source()
        if source is not None and source.address[: len(mesh.address)] != (mesh.address):
            raise ValueError(
                f"the cells of the block {block.address} refer to the points of the "
                f"block {source.address}, which is outside of the block "
                f"{mesh.address} being saved; save the root of the mesh"
            )


def to_dict(mesh: PolyData) -> dict[str, Any]:
    """
    Returns the description of a mesh, or of a subtree of a mesh, and the arrays it
    refers to: a dict with the keys ``"description"`` (JSON values only) and
    ``"arrays"`` (NumPy arrays by name).

    Raises
    ------
    TypeError
        If a key of a block isn't a string or an integer, a configuration holds
        values that aren't JSON values, a class has no label, or a field is ragged.
    ValueError
        If the cells of the subtree refer to points outside of it.
    """
    _check_points(mesh)
    writer = _Writer()
    depth = len(mesh.address)
    blocks = []
    for i, block in enumerate(mesh.blocks(inclusive=True, deep=True)):
        prefix = f"blocks/{i}"
        entry = {
            "path": [_json_key(k, block) for k in block.address[depth:]],
            "container": _labels(block, label_chain(type(block)), "container class"),
            "config": _config(block),
            "point": None,
            "cell": None,
        }
        if block.pointdata is not None:
            entry["point"] = writer.pointdata(block.pointdata, f"{prefix}/point")
        if block.celldata is not None:
            entry["cell"] = writer.celldata(block.celldata, f"{prefix}/cell")
        blocks.append(entry)

    packages = {"sigmaepsilon.mesh": _package_version("sigmaepsilon.mesh")}
    for package in writer.versions:
        packages.setdefault(package, _package_version(package))
    name = getattr(mesh, "_name", None)
    description = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "packages": packages,
        "schema_versions": writer.versions,
        "schemas": writer.schemas,
        "name": name if isinstance(name, str) else None,
        "blocks": blocks,
    }
    return {"description": description, "arrays": writer.arrays}


# ------------------------------------------------------------------------------------
# loading


def check_format(description: Mapping[str, Any]) -> NoneType:
    """
    Raises a `ValueError` if a description isn't one of a `sigmaepsilon.mesh` mesh,
    or has a format version this version can't read.
    """
    if not isinstance(description, Mapping) or description.get("format") != FORMAT:
        raise ValueError(
            f"this is not a {FORMAT} file: it has no format marker {FORMAT!r}"
        )
    format_version = description.get("format_version")
    if not isinstance(format_version, int) or format_version > FORMAT_VERSION:
        raise ValueError(
            f"the format version {format_version!r} of the file is newer than the "
            f"version {FORMAT_VERSION} this version of {FORMAT} reads; update "
            f"{FORMAT}"
        )


def _apply_defaults(holder: Any) -> NoneType:
    """The defaults of the core fields without a value, but not of opaque ones."""
    store, opaque = holder._store, holder.__dict__.get("_opaque_", {})
    for name, spec in type(holder).Schema.fields().items():
        if spec.default is None or name in opaque or store.has_value(name, True):
            continue
        store.write(name, spec.default, core=True)


class _Reader:
    """Builds a mesh from a description and its arrays."""

    def __init__(
        self, arrays: Mapping[str, Any], resolve: Resolve, opaque: frozenset[str]
    ):
        self.arrays = arrays
        self.base = resolve == "base"
        self.opaque = opaque  # the packages whose fields are kept opaque

    def array(self, key: str) -> ndarray:
        try:
            return np.asarray(self.arrays[key])
        except KeyError:
            raise ValueError(f"the array {key!r} is missing") from None

    def resolve(self, registry, labels: list[str], kind: str, where: str) -> type:
        found = registry.lookup(labels, base=self.base)
        if found is None:
            raise TypeError(
                f"{where}: none of the labels {labels} is a registered {kind}; "
                "install the package that defines it"
            )
        cls, label = found
        if label != labels[0] and not self.base:
            warnings.warn(
                f"{where}: the {kind} {labels[0]!r} isn't registered, {label!r} is "
                f"used instead; install the package that defines {labels[0]!r}",
                UserWarning,
                stacklevel=5,
            )
        return cls

    def holder(self, cls: type, entry: Mapping[str, Any], where: str) -> Any:
        holder = cls.__new__(cls)
        store: FieldStore = holder._store
        core = sorted(entry["core"], key=lambda f: f["name"] != cls._primary_)
        opaque = {}
        for field in core:
            name, spec = field["name"], FieldSpec.model_validate(field["spec"])
            value = self.array(field["array"])
            if field["owner"]["package"] in self.opaque:
                # the package warned already
                opaque[name] = {
                    "spec": field["spec"],
                    "owner": field["owner"],
                    "value": value,
                }
                continue
            if not store.is_declared(name):
                opaque[name] = {
                    "spec": field["spec"],
                    "owner": field["owner"],
                    "value": value,
                }
                continue
            try:
                store.write(name, value, core=True, at=spec.at)
            except (TypeError, ValueError) as e:
                raise ValueError(f"{where}: the core field {name!r}: {e}") from e
        if store.n_items is None:  # no field fixed it, e.g. cells without topology
            store.n_items = entry["n"]
        if store.n_items != entry["n"]:
            raise ValueError(
                f"{where}: {store.n_items} items, the description says {entry['n']}"
            )
        for field in entry["data"]:
            name, spec = field["name"], FieldSpec.model_validate(field["spec"])
            try:
                store.write(name, self.array(field["array"]), core=False, spec=spec)
            except (TypeError, ValueError) as e:
                raise ValueError(f"{where}: the user field {name!r}: {e}") from e
        undeclared = [
            n for n, o in opaque.items() if o["owner"]["package"] not in self.opaque
        ]
        if undeclared:
            owners = sorted({opaque[n]["owner"]["package"] for n in undeclared})
            warnings.warn(
                f"{where}: {cls.__name__} doesn't declare the core fields "
                f"{sorted(undeclared)} of {owners}; they are kept as they are and "
                "saved again unchanged",
                UserWarning,
                stacklevel=5,
            )
        if opaque:
            holder.__dict__["_opaque_"] = opaque
        return holder

    def frame(self, entry: Mapping[str, Any] | NoneType) -> ReferenceFrame | NoneType:
        if entry is None:
            return None
        cls = next(
            (_FRAME_CLASSES[c] for c in entry["class"] if c in _FRAME_CLASSES), None
        )
        if cls is None:
            raise TypeError(f"none of the frame classes {entry['class']} is known")
        frame = cls(self.array(entry["axes"]))
        frame._name = entry["name"]
        if entry["origo"] is not None:
            frame._origo = self.array(entry["origo"])
        return frame

    def pointdata(self, cls: type, entry: Mapping[str, Any], where: str) -> PointData:
        pd = self.holder(cls, entry, f"{where}, points")
        pd.__dict__["_frame"] = self.frame(entry["frame"])
        pd.__dict__["_container"] = None
        _apply_defaults(pd)
        return pd

    def celldata(self, entry: Mapping[str, Any], where: str) -> CellData:
        labels = entry["celltype"]
        cls = self.resolve(celltypes, labels, "cell type", where)
        if not (isinstance(cls, type) and issubclass(cls, CellData)):
            raise TypeError(f"{where}: {labels[0]!r} is not a cell type")
        cd = self.holder(cls, entry, f"{where}, cells")
        cd.__dict__["_pointdata"] = None
        cd.__dict__["_container"] = None
        frames = entry["frames"]
        if frames is not None:
            index = None if frames["index"] is None else self.array(frames["index"])
            storage = FrameStorage(self.array(frames["axes"]), len(cd), index=index)
            if storage.form != frames["form"]:
                raise ValueError(
                    f"{where}: the frames are stored as {storage.form!r}, the "
                    f"description says {frames['form']!r}"
                )
            cd._set_frames_(storage)
        _apply_defaults(cd)
        if labels[0] not in celltypes or celltypes[labels[0]] is not cls:
            cd.__dict__["_saved_labels_"] = (list(labels), cls)
        return cd

    def block(self, entry: Mapping[str, Any], cls: type) -> PolyData:
        where = f"block {entry['path']}"
        block = cls()
        labels = entry["container"]
        if containers.lookup(labels[:1], base=self.base) is None:
            block.__dict__["_saved_labels_"] = (list(labels), cls)
        block.config = block.config_class.model_validate(entry["config"])
        if entry["point"] is not None:
            block.pointdata = self.pointdata(cls.pointdata_class, entry["point"], where)
        if entry["cell"] is not None:
            cd = self.celldata(entry["cell"], where)
            block.celldata = cd
            cd.pointdata = block.pointdata
            block.celltype = type(cd)
        return block

    def container(self, entry: Mapping[str, Any]) -> type:
        # the registry of containers holds subclasses of PolyData only
        where = f"block {entry['path']}"
        return self.resolve(containers, entry["container"], "container class", where)


def from_dict(
    d: Mapping[str, Any],
    cls: type[PolyData] = PolyData,
    *,
    resolve: Resolve = "saved",
    migrate: bool = True,
    on_newer: Literal["opaque", "error"] = "opaque",
    on_missing: Literal["opaque", "error"] = "opaque",
) -> PolyData:
    """
    Builds a mesh from the output of :func:`to_dict`.

    The root has the class it was saved with if that is `cls` or a subclass of it,
    and every block below the root and every cell block the class it was saved with.

    Parameters
    ----------
    d: Mapping
        A dict with the keys ``"description"`` and ``"arrays"``.
    cls: type, Optional
        The class asked for. Default is :class:`~sigmaepsilon.mesh.PolyData`.
    resolve: str, Optional
        ``"saved"`` for the classes the mesh was saved with, read through the entry
        points of other packages if necessary. ``"base"`` for the nearest classes of
        `sigmaepsilon.mesh` only, without reading any entry point; core fields of
        other packages are kept opaque. Default is ``"saved"``.
    migrate: bool, Optional
        If False, fields saved with an older schema version raise instead of being
        migrated. Default is True.
    on_newer: str, Optional
        ``"opaque"`` keeps the fields of a package that are newer than the installed
        version as they are, with a warning; ``"error"`` raises. Default is
        ``"opaque"``.
    on_missing: str, Optional
        The same for the fields of a package that isn't installed. Default is
        ``"opaque"``.

    Raises
    ------
    ValueError
        If the description isn't one of a mesh, or doesn't fit its arrays.
    TypeError
        If the saved class of the root isn't `cls` or a subclass of it, or a label is
        known by no class.
    ~sigmaepsilon.mesh.io.migrations.MeshPackageVersionError
        If the fields of a package can't be loaded, see
        :mod:`~sigmaepsilon.mesh.io.migrations`.
    """
    if resolve not in ("saved", "base"):
        raise ValueError(f"resolve must be 'saved' or 'base', got {resolve!r}")
    check_format(d["description"])
    d, opaque = prepare(
        d, resolve=resolve, migrate=migrate, on_newer=on_newer, on_missing=on_missing
    )
    description = d["description"]
    reader = _Reader(d["arrays"], resolve, opaque)

    entries = description["blocks"]
    if not entries or entries[0]["path"] != []:
        raise ValueError("the description has no root block")
    root_cls = reader.container(entries[0])
    if not issubclass(root_cls, cls):
        raise TypeError(
            f"the file holds a {root_cls.__name__}, not a {cls.__name__}: the saved "
            f"class of the root, {entries[0]['container'][0]!r}, isn't {cls.__name__} "
            "or a subclass of it"
        )
    root = reader.block(entries[0], root_cls)
    if description.get("name") is not None:
        root._name = description["name"]
    for entry in entries[1:]:
        block = reader.block(entry, reader.container(entry))
        root[tuple(entry["path"])] = block
    return root
