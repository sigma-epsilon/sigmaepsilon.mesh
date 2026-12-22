"""
The exports of point and cell data: to Awkward, pandas and parquet.

The fields are exported under the names of :attr:`FieldHolder.fields
<sigmaepsilon.mesh.data.holder.FieldHolder.fields>`, the core fields under their
internal names as before version 3.7.
"""

from types import NoneType
from typing import Iterable, Union

import awkward as ak
import numpy as np
from awkward import Array as akArray, Record as akRecord
from numpy import ndarray

__all__ = ["ExportMixin"]


class ExportMixin:
    """
    The export methods of point and cell data, over the fields of a
    :class:`~sigmaepsilon.mesh.data.holder.FieldHolder`.
    """

    def to_numpy(self, key: str) -> ndarray:
        """
        Returns the field with the specified name as a NumPy array.
        """
        return np.asarray(self._legacy_read(key))

    def to_dataframe(self, *args, fields: Iterable[str] | NoneType = None, **kwargs):
        """
        Returns the data of the database as a DataFrame.

        Parameters
        ----------
        *args: tuple, Optional
            Positional arguments to specify fields.
        fields: Iterable[str], Optional
            Valid field names to include in the parquet files.
        **kwargs: dict, Optional
            Keyword arguments forwarded to :func:`awkward.to_dataframe`.

        Returns
        -------
        pandas.DataFrame
        """
        akdb = self.to_ak(*args, fields=fields)
        return ak.to_dataframe(akdb, **kwargs)

    def to_parquet(
        self,
        path: str,
        *args,
        fields: Iterable[str] | NoneType = None,
        **kwargs,
    ) -> None:
        """
        Saves the data of the database to a parquet file.

        Parameters
        ----------
        *args: tuple, Optional
            Positional arguments to specify fields.
        path: str
            Path of the file being created.
        fields: Iterable[str], Optional
            Valid field names to include in the parquet files.
        **kwargs: dict, Optional
            Keyword arguments forwarded to :func:`awkward.to_parquet`.
        """
        akdb = self.to_ak(*args, fields=fields)
        ak.to_parquet(akdb, path, **kwargs)

    @classmethod
    def from_parquet(cls, path: str):
        """
        Reads the data from a parquet file written by :meth:`to_parquet`.

        Parameters
        ----------
        path: str
            Path of the file.
        """
        return cls(wrap=ak.from_parquet(path))

    def to_ak(
        self,
        *args,
        fields: Iterable[str] | NoneType = None,
        asarray: bool = False,
    ) -> Union[akArray, akRecord]:
        """
        Returns the database with a specified set of fields as either
        an Awkward Record, or an Awkward Array.

        Parameters
        ----------
        *args: tuple, Optional
            Positional arguments to specify fields.
        fields: Iterable[str], Optional
            Valid field names to include in the returned objects.
        asarray: bool, Optional
            If True, the database is turned onto an Awkward Array before
            saving to file. Default is False.
        """
        if asarray:
            return self.to_akarray(*args, fields=fields)
        else:
            return self.to_akrecord(*args, fields=fields)

    def to_akarray(self, *args, fields: Iterable[str] | NoneType = None) -> akArray:
        """
        Returns the data of the mesh as an Awkward array.

        Parameters
        ----------
        *args: tuple, Optional
            Positional arguments to specify fields.
        fields: Iterable[str], Optional
            Valid field names to include in the returned objects.
        """
        ldb = self.to_list(*args, fields=fields)
        return ak.from_iter(ldb)

    def to_akrecord(self, *args, fields: Iterable[str] | NoneType = None) -> akRecord:
        """
        Returns the data of the mesh as an Awkward record.

        Parameters
        ----------
        *args: tuple, Optional
            Positional arguments to specify fields.
        fields: Iterable[str], Optional
            Valid field names to include in the returned objects.
        """
        return self._record._zip(self._select_fields(*args, fields=fields))

    def to_dict(self, *args, fields: Iterable[str] | NoneType = None) -> dict:
        """
        Returns data of the object as a dictionary. Unless fields
        are specified, all fields are returned.

        Parameters
        ----------
        *args: tuple, Optional
            Positional arguments to specify fields.
        fields: Iterable[str], Optional
            A list of keys that might identify data in a database.
            Default is None.
        """
        record = self._record
        return {f: record[f] for f in self._select_fields(*args, fields=fields)}

    def _select_fields(
        self, *args, fields: Iterable[str] | NoneType = None
    ) -> list[str]:
        """
        Returns the names of the selected fields, or the names of all fields if
        nothing is selected. Raises a `KeyError` for unknown names.
        """
        selected = [] if fields is None else list(fields)
        selected.extend(args)

        available = self._legacy_fields()

        if len(selected) == 0:
            return available

        for f in selected:
            if f not in available:
                raise KeyError(f"Field {f} not found.")

        return selected

    def to_list(self, *args, fields: Iterable[str] | NoneType = None) -> list:
        """
        Returns data of the object as lists. Unless fields are
        specified, all fields are returned.

        Parameters
        ----------
        *args: tuple, Optional
            Positional arguments to specify fields.
        fields: Iterable[str], Optional
            A list of keys that might identify data in a database.
            Default is None.
        """
        return self.to_akrecord(*args, fields=fields).to_list()
