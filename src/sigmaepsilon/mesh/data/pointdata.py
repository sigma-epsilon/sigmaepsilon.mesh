from typing import ClassVar, Union, Iterable, Optional
from types import NoneType

import numpy as np
from numpy import ndarray
from awkward import Record as akRecord

from sigmaepsilon.core import classproperty
from sigmaepsilon.math.linalg import ReferenceFrame as FrameLike
from sigmaepsilon.math.logical import isboolarray, isintegerarray
from sigmaepsilon.math.linalg.sparse import csr_matrix

from .._deprecation import renamed_keyword
from .akwrapper import AkWrapper
from .meta import DataMeta
from ._state import frame_from_state, frame_to_state
from ..space import CartesianFrame, PointCloud
from ..typing import PolyDataProtocol
from ..utils import collect_nodal_data

__all__ = ["PointData"]


def gen_frame(coords: ndarray) -> CartesianFrame:
    return CartesianFrame(dim=coords.shape[1])


class PointData(AkWrapper, metaclass=DataMeta):
    """
    A class to handle data related to the pointcloud of a polygonal mesh.

    The class is technicall a wrapper around an `awkward.Record` instance.

    .. warning::
       Internal variables used during calculations begin with two leading underscores. Try
       to avoid leading double underscores when assigning custom data to a PointData instance,
       unless you are sure, that it is of no importance for the correct behaviour of the
       class instances.

    Parameters
    ----------
    x: numpy.ndarray, Optional
        Coordinates of some points as a 2d NumPy float array. It can also be the first
        positional argument. Default is `None`.
    points: numpy.ndarray, Optional
        Same as `x`. Default is `None`.
    coords: numpy.ndarray, Optional
        Deprecated, use `x`.
    frame: CartesianFrame, Optional
        The coordinate frame the points are understood in. Default is `None`, which
        means the standard global frame (the ambient frame).

    Example
    -------
    >>> from sigmaepsilon.mesh import CartesianFrame, PointData, triangulate
    >>> frame = CartesianFrame(dim=3)
    >>> coords = triangulate(size=(800, 600), shape=(10, 10))[0]
    >>> pd = PointData(x=coords, frame=frame)
    >>> pd.activity = np.ones((len(pd)), dtype=bool)
    >>> pd.id = np.arange(len(pd))
    """

    pointcloud_class: ClassVar[type[PointCloud]] = PointCloud
    _frame_class_ = CartesianFrame
    _attr_map_ = {
        "x": "__x",  # coordinates
        "activity": "__activity",  # activity of the points
        "id": "__id",  # global indices of the points
    }

    def __init__(
        self,
        *args,
        points: Optional[Union[ndarray, NoneType]] = None,
        x: Optional[Union[ndarray, NoneType]] = None,
        wrap: Optional[Union[akRecord, NoneType]] = None,
        fields: Optional[Union[Iterable, NoneType]] = None,
        frame: Optional[Union[CartesianFrame, NoneType]] = None,
        db: Optional[Union[akRecord, NoneType]] = None,
        container: Optional[Union[PolyDataProtocol, NoneType]] = None,
        coords: Optional[Union[ndarray, NoneType]] = None,
        **kwargs,
    ):
        x = renamed_keyword(self, "coords", coords, "x", x)

        if db is not None:
            wrap = db
        elif wrap is None:
            fields = {} if fields is None else fields
            assert isinstance(fields, dict)

            X = None

            if len(args) > 0:
                if isinstance(args[0], np.ndarray):
                    X = args[0]
            else:
                X = points if x is None else x

            if X is None:
                raise ValueError("Coordinates must be specified.")

            if not isinstance(X, ndarray):
                raise TypeError("Coordinates must be specified as a NumPy array!")

            fields[self._dbkey_x_] = X
            nP = len(X)

            for k, v in kwargs.items():
                if isinstance(v, np.ndarray):
                    if v.shape[0] == nP:
                        fields[k] = v

        # coordinate frame
        if not isinstance(frame, FrameLike):
            if x is not None:
                frame = gen_frame(x)

        self._frame = frame

        super().__init__(*args, wrap=wrap, fields=fields, **kwargs)
        self._container = container

    def __getstate__(self) -> dict:
        # the container is left out, it is set by the container itself
        state = super().__getstate__()
        state["_container"] = None
        state["_frame"] = frame_to_state(self._frame)
        return state

    def __setstate__(self, state: dict) -> None:
        super().__setstate__(state)
        self._frame = frame_from_state(state["_frame"])

    def __copy__(self) -> "PointData":
        frame = frame_from_state(frame_to_state(self.frame))
        result = type(self)(db=self._wrapped, frame=frame)

        for k, v in self.__dict__.items():
            if k not in result.__dict__:
                setattr(result, k, v)

        return result

    @classproperty
    def _dbkey_id_(cls) -> str:
        return cls._attr_map_["id"]

    @classproperty
    def _dbkey_x_(cls) -> str:
        return cls._attr_map_["x"]

    @classproperty
    def _dbkey_activity_(cls) -> str:
        return cls._attr_map_["activity"]

    @property
    def has_id(self) -> bool:
        """
        Returns `True` if the points are equipped with IDs, `False` if
        they are not.
        """
        return self._dbkey_id_ in self._wrapped.fields

    @property
    def has_x(self) -> bool:
        """
        Returns `True` if the instance is equipped with coordinates, `False`
        if it isn't.
        """
        return self._dbkey_x_ in self._wrapped.fields

    @property
    def has_activity(self) -> bool:
        """
        Returns `True` if the instance is equipped with activity information, ű
        `False` if it isn't.
        """
        return self._dbkey_activity_ in self._wrapped.fields

    @property
    def container(self) -> PolyDataProtocol:
        """
        Returns the container object of the block.
        """
        return self._container

    @container.setter
    def container(self, value: PolyDataProtocol) -> None:
        """
        Sets the container of the block.
        """
        assert isinstance(value, PolyDataProtocol)
        self._container = value

    @property
    def frame(self) -> FrameLike:
        """
        Returns the frame of the underlying pointcloud.
        """
        result = None

        if isinstance(self._frame, FrameLike):
            result = self._frame

        if result is None:
            dim = self.x.shape[-1]
            result = self._frame_class_(dim=dim)

        return result

    @property
    def activity(self) -> ndarray:
        """
        Returns the activity of the points as an 1d NumPy bool array.
        """
        return self._wrapped[self._dbkey_activity_].to_numpy()

    @activity.setter
    def activity(self, value: ndarray) -> None:
        """
        Sets the activity of the points with an 1d NumPy bool array.
        """
        if not isinstance(value, ndarray):
            raise TypeError(f"Expected a NumPy array, got {type(value)}.")

        if not isboolarray(value):
            raise ValueError(f"Expected a boolean array, got dtype {value.dtype}.")

        if not len(value.shape) == 1:
            raise ValueError("The provided array must be 1 dimensional.")

        if self.has_x and not len(value) == len(self):
            raise ValueError(
                f"The provided array contains {len(value)} values, but there are "
                f"{len(self)} points in the dataset."
            )

        self._wrapped[self._dbkey_activity_] = value

    @property
    def x(self) -> ndarray:
        """
        Returns the coordinates as a 2d NumPy array.
        """
        return self._wrapped[self._dbkey_x_].to_numpy()

    @x.setter
    def x(self, value: ndarray) -> None:
        """
        Sets the coordinates with a 2d NumPy float array.
        """
        if not isinstance(value, ndarray):
            raise TypeError(f"Expected a NumPy array, got {type(value)}")

        if not len(value.shape) == 2:
            raise ValueError("The provided array must be 2 dimensional.")

        self._wrapped[self._dbkey_x_] = value.astype(float)

    @property
    def id(self) -> ndarray:
        """
        Returns the IDs of the points as an 1d NumPy integer array.
        """
        return self._wrapped[self._dbkey_id_].to_numpy()

    @id.setter
    def id(self, value: ndarray) -> None:
        """
        Sets the IDs of the points with an 1d NumPy integer array.
        """
        if not isinstance(value, ndarray):
            raise TypeError(f"Expected a NumPy array, got {type(value)}")

        if not isintegerarray(value):
            raise ValueError(f"Expected an integer array, got dtype {value.dtype}.")

        if not len(value.shape) == 1:
            raise ValueError("The provided array must be 1 dimensional.")

        if self.has_x and not len(value) == len(self):
            raise ValueError(
                f"The provided array contains {len(value)} values, but there are "
                f"{len(self)} points in the dataset."
            )

        self._wrapped[self._dbkey_id_] = value.astype(int)

    def pointcloud(self) -> PointCloud:
        """
        Returns the points as an instance of `pointcloud_class`, with the frame and
        the global indices of the points.

        Examples
        --------
        >>> import numpy as np
        >>> from sigmaepsilon.mesh import PointData
        >>> PointData(x=np.eye(3)).pointcloud().shape
        (3, 3)
        """
        inds = self.id if self.has_id else None
        return self.pointcloud_class(self.x, frame=self.frame, inds=inds)

    def pull(self, key: str, ndf: Union[ndarray, csr_matrix] = None) -> ndarray:
        """
        Pulls data from the cells in the model. The pulled data is either copied or
        distributed according to a measure.

        Parameters
        ----------
        key: str
            A field key to identify data in the databases of the attached
            CellData instances of the blocks.
        ndf: Union[numpy.ndarray, csr_matrix], Optional
            The nodal distribution factors to use. If not provided, the
            default factors are used. Default is None.

        See Also
        --------
        :func:`~sigmaepsilon.mesh.data.polydata.PolyData.nodal_distribution_factors`
        :func:`~sigmaepsilon.mesh.utils.utils.collect_nodal_data`
        """
        source: PolyDataProtocol = self.container.source()

        if ndf is None:
            ndf = source.nodal_distribution_factors()

        if isinstance(ndf, ndarray):
            ndf = csr_matrix(ndf)

        blocks = list(source.cellblocks(inclusive=True))
        b = blocks.pop(0)
        cids = b.celldata.id
        topo = b.celldata.nodes
        celldata = b.celldata[key].to_numpy()

        if len(celldata.shape) == 1:
            nE, nNE = topo.shape
            celldata = np.repeat(celldata, nNE).reshape(nE, nNE)

        shp = [len(self)] + list(celldata.shape[2:])
        res = np.zeros(shp, dtype=float)
        collect_nodal_data(celldata, topo, cids, ndf, res)

        for b in blocks:
            cids = b.celldata.id
            topo = b.celldata.nodes
            celldata = b.celldata[key].to_numpy()
            if len(celldata.shape) == 1:
                nE, nNE = topo.shape
                celldata = np.repeat(celldata, nNE).reshape(nE, nNE)
            collect_nodal_data(celldata, topo, cids, ndf, res)

        return res
