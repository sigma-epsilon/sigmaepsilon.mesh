"""
The ``.npz`` format: a NumPy archive with one member per array and the description
as a JSON member. It needs nothing beyond NumPy. Members are read when they are
used, but always whole.
"""

import json
import os
import zipfile
from pathlib import Path
from types import NoneType
from typing import Any

import numpy as np

from ..description import check_format
from . import StorageBackend

__all__ = ["NpzBackend"]

# the member that holds the description, as UTF-8 encoded JSON
DESCRIPTION = "__description__"


def not_a_mesh_file(path: Path, reason: Any) -> ValueError:
    return ValueError(f"{str(path)!r} is not a sigmaepsilon.mesh file: {reason}")


class NpzBackend(StorageBackend):
    """
    The ``.npz`` format.

    Options of ``save``: ``compress`` (bool, default False) compresses the members.
    """

    name = "npz"
    suffixes = (".npz",)

    def write(  # pylint: disable=arguments-differ
        self, path: Path, d: dict[str, Any], *, compress: bool = False
    ) -> NoneType:
        description = json.dumps(d["description"]).encode("utf-8")
        members = {DESCRIPTION: np.frombuffer(description, dtype=np.uint8)}
        members.update(d["arrays"])
        savez = np.savez_compressed if compress else np.savez
        # written next to the target and moved, so a failed write leaves no broken file
        temporary = path.with_name(f".{path.name}.tmp")
        try:
            with open(temporary, "wb") as file:
                savez(file, **members)
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()

    def read(self, path: Path, build) -> Any:
        try:
            archive = np.load(path, allow_pickle=False)
        except (ValueError, OSError, zipfile.BadZipFile) as e:
            if isinstance(e, FileNotFoundError):
                raise
            raise not_a_mesh_file(path, e) from e
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise not_a_mesh_file(path, "it is not a NumPy archive")
        with archive:
            if DESCRIPTION not in archive.files:
                raise not_a_mesh_file(path, "it has no description")
            try:
                description = json.loads(archive[DESCRIPTION].tobytes())
            except (ValueError, UnicodeDecodeError) as e:
                raise not_a_mesh_file(path, e) from e
            check_format(description)
            arrays = _Members(archive)
            return build({"description": description, "arrays": arrays})


class _Members:
    """The arrays of an archive, read when they are used."""

    def __init__(self, archive):
        self._archive = archive

    def __getitem__(self, key: str) -> np.ndarray:
        if key == DESCRIPTION or key not in self._archive.files:
            raise KeyError(key)
        return self._archive[key]
