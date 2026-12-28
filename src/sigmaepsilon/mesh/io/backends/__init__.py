"""
The file formats of meshes, chosen by the suffix of the file name.

Every format stores the description of :mod:`~sigmaepsilon.mesh.io.description` and
its arrays, so each is a full round trip of a mesh. There is no default format: a
name without a suffix, or with a suffix no format is registered for, raises a
`ValueError`. Suffixes are compared case-insensitively, and a suffix belongs to one
format only.

========  ===================  ===========================================
Format    Suffixes             Requires
========  ===================  ===========================================
npz       ``.npz``             nothing
hdf5      ``.h5``, ``.hdf5``   ``h5py``, ``pip install sigmaepsilon.mesh[hdf5]``
========  ===================  ===========================================

Examples
--------
>>> from sigmaepsilon.mesh.io.backends import backend_for, suffixes
>>> backend_for("model.NPZ").name
'npz'
>>> ".h5" in suffixes()
True
>>> backend_for("model")
Traceback (most recent call last):
...
ValueError: The file name 'model' has no suffix, so it names no format; use one of .h5, .hdf5, .npz
"""

import os
from abc import ABC, abstractmethod
from pathlib import Path
from types import NoneType
from typing import Any, ClassVar

__all__ = [
    "StorageBackend",
    "register_backend",
    "backend_for",
    "backends",
    "suffixes",
    "save",
    "load",
]

PathLike = str | os.PathLike


class StorageBackend(ABC):
    """
    A file format: it writes the output of
    :func:`~sigmaepsilon.mesh.io.description.to_dict` to a file and reads it back.

    Attributes
    ----------
    name: str
        The name of the format.
    suffixes: tuple[str, ...]
        The suffixes of its files, with the dot, in lower case.
    available: bool
        False if a dependency of the format is missing.
    install: str or None
        What to install to make the format available, for the message.
    """

    name: ClassVar[str]
    suffixes: ClassVar[tuple[str, ...]]
    available: ClassVar[bool] = True
    install: ClassVar[str | NoneType] = None

    def check_available(self) -> NoneType:
        """Raises an `ImportError` if a dependency of the format is missing."""
        if not self.available:
            raise ImportError(
                f"The {self.name} format needs {self.install}; install it with "
                f"`pip install sigmaepsilon.mesh[{self.name}]`"
            )

    @abstractmethod
    def write(self, path: Path, d: dict[str, Any], **options) -> NoneType:
        """
        Writes a description and its arrays to `path`, replacing the file if there
        is one.
        """

    @abstractmethod
    def read(self, path: Path, build) -> Any:
        """
        Reads the description of the file at `path`, checks it with
        :func:`~sigmaepsilon.mesh.io.description.check_format`, and returns
        ``build(d)`` for the description and its arrays. The arrays may be read
        lazily, while `build` runs.
        """


_backends: dict[str, StorageBackend] = {}


def register_backend(backend: StorageBackend) -> StorageBackend:
    """
    Registers a file format for its suffixes and returns it.

    Raises
    ------
    ValueError
        If a suffix doesn't start with a dot or belongs to another format.
    """
    for suffix in backend.suffixes:
        if not suffix.startswith(".") or suffix != suffix.lower():
            raise ValueError(
                f"the suffix {suffix!r} of the format {backend.name!r} must start "
                "with a dot and be in lower case"
            )
        other = _backends.get(suffix)
        if other is not None and other.name != backend.name:
            raise ValueError(
                f"the suffix {suffix!r} belongs to the format {other.name!r} already"
            )
    for suffix in backend.suffixes:
        _backends[suffix] = backend
    return backend


def suffixes() -> list[str]:
    """The suffixes that name a format, sorted."""
    return sorted(_backends)


def backends() -> dict[str, StorageBackend]:
    """The registered formats, by name."""
    return {b.name: b for b in _backends.values()}


def backend_for(path: PathLike) -> StorageBackend:
    """
    Returns the format of a file, named by the suffix of its name.

    Raises
    ------
    ValueError
        If the name has no suffix, or a suffix that names no format.
    """
    suffix = Path(path).suffix
    known = ", ".join(suffixes())
    if not suffix:
        raise ValueError(
            f"The file name {str(path)!r} has no suffix, so it names no format; use "
            f"one of {known}"
        )
    backend = _backends.get(suffix.lower())
    if backend is None:
        raise ValueError(
            f"No format is registered for the suffix {suffix!r} of {str(path)!r}; "
            f"use one of {known}"
        )
    return backend


def save(mesh: Any, path: PathLike, **options) -> NoneType:
    """
    Saves a mesh, or the subtree of a block, in the format named by the suffix of
    `path`. The options are those of the format.
    """
    backend = backend_for(path)
    backend.check_available()
    backend.write(Path(path), mesh.to_dict(), **options)


def load(path: PathLike, cls: type | NoneType = None, **policy) -> Any:
    """
    Loads a mesh from a file in the format named by the suffix of `path`. The
    keyword arguments are those of :meth:`~sigmaepsilon.mesh.PolyData.load`.
    """
    from ..description import from_dict  # pylint: disable=import-outside-toplevel

    if cls is None:
        from ...data.polydata import PolyData  # pylint: disable=import-outside-toplevel

        cls = PolyData
    backend = backend_for(path)
    backend.check_available()
    return backend.read(Path(path), lambda d: from_dict(d, cls, **policy))


from .npz import NpzBackend  # noqa: E402
from .hdf5 import Hdf5Backend  # noqa: E402

register_backend(NpzBackend())
register_backend(Hdf5Backend())
