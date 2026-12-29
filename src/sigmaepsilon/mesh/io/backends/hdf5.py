"""
The HDF5 format (``.h5``, ``.hdf5``), through `h5py`, an optional dependency:
``pip install sigmaepsilon.mesh[hdf5]``.

The arrays are datasets at the paths of their names, ``/blocks/<i>/point/core/x``
and so on, where ``i`` is the place of the block in tree order. The datasets are
chunked along the item axis, so a range of points or cells can be read alone, and
compressed with gzip per chunk. The root group holds the format marker, the format
version and the description, as JSON, in its attributes, so the description is read
without reading any array.
"""

import json
import os
from pathlib import Path
from types import NoneType
from typing import Any

import numpy as np

from ...config import __hash5py__
from ..description import check_format
from . import StorageBackend
from .npz import not_a_mesh_file

__all__ = ["Hdf5Backend"]

# the size of a chunk, in bytes, along the item axis
CHUNK_BYTES = 1 << 20


def _chunks(array: np.ndarray) -> tuple[int, ...] | NoneType:
    if array.ndim == 0 or array.size == 0:
        return None
    row = array.itemsize * int(np.prod(array.shape[1:]))
    rows = max(1, min(array.shape[0], CHUNK_BYTES // max(row, 1)))
    return (rows, *array.shape[1:])


class Hdf5Backend(StorageBackend):
    """
    The HDF5 format.

    Options of ``save``: ``compression`` (default ``"gzip"``, None for none) and
    ``compression_opts``, passed on to :meth:`h5py.Group.create_dataset`.
    """

    name = "hdf5"
    suffixes = (".h5", ".hdf5")
    available = __hash5py__
    install = "h5py"

    def write(  # pylint: disable=arguments-differ
        self,
        path: Path,
        d: dict[str, Any],
        *,
        compression: str | NoneType = "gzip",
        compression_opts: Any = None,
    ) -> NoneType:
        import h5py  # pylint: disable=import-outside-toplevel

        description = d["description"]
        temporary = path.with_name(f".{path.name}.tmp")
        try:
            with h5py.File(temporary, "w") as file:
                file.attrs["format"] = description["format"]
                file.attrs["format_version"] = description["format_version"]
                file.attrs["description"] = json.dumps(description)
                for key, array in d["arrays"].items():
                    chunks = _chunks(array)
                    file.create_dataset(
                        key,
                        data=array,
                        chunks=chunks,
                        compression=compression if chunks else None,
                        compression_opts=compression_opts if chunks else None,
                    )
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()

    def read(self, path: Path, build) -> Any:
        import h5py  # pylint: disable=import-outside-toplevel

        if not path.exists():
            raise FileNotFoundError(f"No such file: {str(path)!r}")
        try:
            file = h5py.File(path, "r")
        except OSError as e:
            raise not_a_mesh_file(path, e) from e
        with file:
            check_format(
                {
                    "format": _text(file.attrs.get("format")),
                    "format_version": _int(file.attrs.get("format_version")),
                }
            )
            try:
                description = json.loads(file.attrs["description"])
            except (KeyError, ValueError) as e:
                raise not_a_mesh_file(path, f"it has no description: {e!r}") from e
            check_format(description)
            return build({"description": description, "arrays": _Datasets(file)})


def _text(value: Any) -> Any:
    return value.decode() if isinstance(value, bytes) else value


def _int(value: Any) -> Any:
    return int(value) if isinstance(value, np.integer) else value


class _Datasets:
    """The arrays of a file, read when they are used."""

    def __init__(self, file):
        self._file = file

    def __getitem__(self, key: str) -> np.ndarray:
        import h5py  # pylint: disable=import-outside-toplevel

        item = self._file.get(key)
        if not isinstance(item, h5py.Dataset):
            raise KeyError(key)
        return item[()]
