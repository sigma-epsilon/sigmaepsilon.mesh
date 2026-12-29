"""
The exports of point and cell data: to Awkward, pandas and parquet.

The fields are exported under the names of :attr:`FieldHolder.fields
<sigmaepsilon.mesh.data.holder.FieldHolder.fields>`: each field is a column under its
name, the core fields first, then the user fields.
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

        Parameters
        ----------
        key: str
            The name of the field, as in :attr:`fields`.
        """
        return np.asarray(self._read_field(key))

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
        Reads the data from a parquet file written by :meth:`to_parquet`. The ids are
        left out, they are computed from the place of the block in a mesh.

        Parameters
        ----------
        path: str
            Path of the file.

        Examples
        --------
        >>> import os, tempfile
        >>> import numpy as np
        >>> from sigmaepsilon.mesh import PointData
        >>> pd = PointData(x=np.zeros((2, 3)))
        >>> pd["T"] = np.ones(2)
        >>> path = os.path.join(tempfile.mkdtemp(), "points.parquet")
        >>> pd.to_parquet(path)
        >>> PointData.from_parquet(path).fields
        ['x', 'T']
        """
        array = ak.from_parquet(path)
        columns = {name: ak.to_numpy(array[name]) for name in array.fields}
        columns.pop("id", None)
        primary = cls._primary_
        if primary not in columns:
            raise ValueError(
                f"The file has no column {primary!r}. The files of version 3.6, whose "
                "columns have the internal names of the fields (`__x`, `_topology`), "
                "are read by version 3.8, which writes them again with the names of "
                "the fields."
            )
        return cls(**{primary: columns.pop(primary)}, fields=columns)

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
        Returns the fields as an Awkward array of records, one record per item. The
        same as :meth:`to_akrecord`.

        Parameters
        ----------
        *args: tuple, Optional
            Positional arguments to specify fields.
        fields: Iterable[str], Optional
            Valid field names to include in the returned objects.
        """
        return self.to_akrecord(*args, fields=fields)

    def to_akrecord(self, *args, fields: Iterable[str] | NoneType = None) -> akArray:
        """
        Returns the fields as an Awkward array of records, one record per item. Each
        field is a column built from its array, without going through Python lists.

        Parameters
        ----------
        *args: tuple, Optional
            Positional arguments to specify fields.
        fields: Iterable[str], Optional
            Valid field names to include in the returned objects.

        Examples
        --------
        >>> import numpy as np
        >>> from sigmaepsilon.mesh import PointData
        >>> pd = PointData(x=np.zeros((2, 3)), activity=True)
        >>> pd.to_akrecord().fields
        ['x', 'activity']
        """
        columns = self.to_dict(*args, fields=fields)
        if not columns:
            return ak.Array(np.empty(len(self)))[:0]
        return ak.zip(
            {
                k: v if isinstance(v, akArray) else ak.from_numpy(v)
                for k, v in columns.items()
            },
            depth_limit=1,
        )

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
        result = {}
        for name in self._select_fields(*args, fields=fields):
            value = self._export_read(name)
            if not isinstance(value, akArray):
                # uniform values are read as broadcast views
                value = np.ascontiguousarray(value)
            result[name] = value
        return result

    def _select_fields(
        self, *args, fields: Iterable[str] | NoneType = None
    ) -> list[str]:
        """
        Returns the names of the selected fields, or the names of all fields if
        nothing is selected. Raises a `KeyError` for unknown names.
        """
        selected = [] if fields is None else list(fields)
        selected.extend(args)
        if len(selected) == 0:
            return self._export_names()
        return [self._export_key(f) for f in selected]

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
