from typing import ClassVar, Union, Iterable, Optional
from types import NoneType

import numpy as np
from numpy import ndarray
from awkward import Record as akRecord

from sigmaepsilon.core import classproperty
from sigmaepsilon.math.linalg import ReferenceFrame as FrameLike
from sigmaepsilon.math.linalg.sparse import csr_matrix

from .._deprecation import renamed_keyword, warn_deprecated
from .akwrapper import AkWrapper
from .fields import FieldSpec
from .holder import id_property
from .meta import DataMeta
from ._state import frame_from_state, frame_to_state
from ..space import CartesianFrame, PointCloud
from ..typing import PolyDataProtocol
from ..utils import collect_nodal_data

__all__ = ["PointData"]


def _copy_frame(frame: FrameLike | NoneType) -> FrameLike | NoneType:
    # frames of sigmaepsilon.math have no parent, their axes are in the ambient frame
    return frame_from_state(frame_to_state(frame))


def gen_frame(coords: ndarray) -> CartesianFrame:
    return CartesianFrame(dim=coords.shape[1])


class PointData(AkWrapper, metaclass=DataMeta):
    """
    A class to handle data related to the pointcloud of a polygonal mesh.

    The core fields are the coordinates `x`, the `activity` and the global indices
    `id` of the points. Any other field with one value per point is a user field,
    stored in `data`; ``pd["name"]`` is a shortcut for ``pd.data["name"]``. See
    :mod:`~sigmaepsilon.mesh.data.fields`.

    Parameters
    ----------
    x: numpy.ndarray, Optional
        Coordinates of some points as a 2d NumPy float array. It can also be the first
        positional argument. Default is `None`.
    points: numpy.ndarray, Optional
        Same as `x`. Default is `None`.
    activity: numpy.ndarray or bool, Optional
        The activity of the points, a bool for each of them or one for all. Default
        is `None`.
    id: numpy.ndarray, Optional
        The global indices of the points. Default is `None`.
    coords: numpy.ndarray, Optional
        Deprecated, use `x`.
    frame: CartesianFrame, Optional
        The coordinate frame the points are understood in. The points keep a copy of
        it, fixed after construction. Default is `None`, which means the standard
        global frame (the ambient frame).
    fields: dict, Optional
        User fields to add, by name. Default is `None`.
    **kwargs: dict, Optional
        Every NumPy array among them with a value for every point is added as a user
        field.

    Example
    -------
    >>> from sigmaepsilon.mesh import CartesianFrame, PointData, triangulate
    >>> frame = CartesianFrame(dim=3)
    >>> coords = triangulate(size=(800, 600), shape=(10, 10))[0]
    >>> pd = PointData(x=coords, frame=frame)
    >>> pd.activity = np.ones((len(pd)), dtype=bool)
    >>> pd["temperature"] = np.full(len(pd), 20.0)
    >>> list(pd.core), list(pd.data)
    (['x', 'activity'], ['temperature'])
    """

    class Schema:
        x = FieldSpec(kind="array", dtype="float64")
        activity = FieldSpec(kind="scalar", dtype="bool")
        id = FieldSpec(kind="scalar", dtype="int64")

    pointcloud_class: ClassVar[type[PointCloud]] = PointCloud
    _frame_class_ = CartesianFrame
    _primary_ = "x"
    # the internal names of the fields until 3.6, see `compat`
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

        if wrap is not None:
            self._legacy_load(wrap)
        else:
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

            self.x = X

            ids = kwargs.pop("id", None)
            core = type(self).Schema.fields()
            for name in [k for k in kwargs if k in core]:
                self.core.set(name, kwargs.pop(name))
            if ids is not None:
                self.id = ids  # deprecated, warns

            nP = len(X)
            fields = {} if fields is None else dict(fields)
            for k, v in kwargs.items():
                if isinstance(v, np.ndarray) and len(v) == nP:
                    fields.setdefault(k, v)

            for k, v in fields.items():
                self._write_any(k, v)

        # coordinate frame, a copy so that changing the given one doesn't move the points
        if isinstance(frame, FrameLike):
            frame = _copy_frame(frame)
        elif x is not None:
            frame = gen_frame(x)

        self._frame = frame
        self._container = container
        self._apply_defaults()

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
        result = super().__copy__()
        result._frame = _copy_frame(self._frame)
        result._container = None
        return result

    @classproperty
    def _dbkey_id_(cls) -> str:
        warn_deprecated(f"{cls.__name__}._dbkey_id_", f"{cls.__name__}.id")
        return cls._attr_map_["id"]

    @classproperty
    def _dbkey_x_(cls) -> str:
        warn_deprecated(f"{cls.__name__}._dbkey_x_", f"{cls.__name__}.x")
        return cls._attr_map_["x"]

    @classproperty
    def _dbkey_activity_(cls) -> str:
        warn_deprecated(f"{cls.__name__}._dbkey_activity_", f"{cls.__name__}.activity")
        return cls._attr_map_["activity"]

    id = id_property("points")

    @property
    def has_id(self) -> bool:
        """
        Returns `True` if the points have global ids: they are in a mesh, or were
        given.
        """
        return self._store.has_value("id", True) or self._computed_id_() is not None

    @property
    def has_x(self) -> bool:
        """
        Returns `True` if the instance is equipped with coordinates, `False`
        if it isn't.
        """
        return self._store.has_value("x", True)

    @property
    def has_activity(self) -> bool:
        """
        Returns `True` if the instance is equipped with activity information,
        `False` if it isn't.
        """
        return self._store.has_value("activity", True)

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
        Returns the frame of the points, as a new frame object: orienting it doesn't
        change the points. The frame is fixed after construction.
        """
        result = None

        if isinstance(self._frame, FrameLike):
            result = _copy_frame(self._frame)

        if result is None:
            dim = self.x.shape[-1]
            result = self._frame_class_(dim=dim)

        return result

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
        Collects a field of the cells at the points. The values at the nodes of the
        cells that meet at a point are averaged, weighted by nodal distribution
        factors.

        A field with location ``"cell"`` has the same value at every node of a cell,
        a field with location ``"node"`` has its own value at each node. Cell blocks
        without the field are left out.

        Parameters
        ----------
        key: str
            The name of a field of the cells.
        ndf: Union[numpy.ndarray, csr_matrix], Optional
            The nodal distribution factors of all the cells of the mesh, one row per
            cell. By default the cells are weighted by their volumes, over the cell
            blocks that have the field, so the factors of every point sum to one.

        Returns
        -------
        numpy.ndarray
            An array of shape (nP, ...), with one row per point and the component axes
            of the field. Points that no cell with the field refers to get zeros.

        Examples
        --------
        >>> import numpy as np
        >>> from sigmaepsilon.mesh import PolyData, PointData, grid
        >>> from sigmaepsilon.mesh.space import CartesianFrame
        >>> from sigmaepsilon.mesh.cells import H8
        >>> frame = CartesianFrame(dim=3)
        >>> coords, topo = grid(size=(2, 1, 1), shape=(2, 1, 1), eshape="H8")
        >>> mesh = PolyData(PointData(x=coords, frame=frame), H8(topology=topo, frames=frame))
        >>> mesh.celldata["damage"] = np.array([0.0, 1.0])
        >>> damage = mesh.pointdata.pull("damage")
        >>> damage.shape, sorted(set(damage.round(3).tolist()))
        ((12,), [0.0, 0.5, 1.0])

        See Also
        --------
        :func:`~sigmaepsilon.mesh.data.celldata.CellData.pull`
        :func:`~sigmaepsilon.mesh.data.polydata.PolyData.nodal_distribution_factors`
        :func:`~sigmaepsilon.mesh.utils.utils.collect_nodal_data`
        """
        source: PolyDataProtocol = self.container.source()
        blocks = []
        for block in source.cellblocks(inclusive=True):
            values = block.celldata._nodal_values_(key)
            if values is not None:
                blocks.append((block.celldata, values))
        if not blocks:
            raise KeyError(f"No cell block of the mesh has a field {key!r}")

        shape = (len(self),) + blocks[0][1].shape[2:]
        res = np.zeros(shape, dtype=float)

        if ndf is not None:
            if isinstance(ndf, ndarray):
                ndf = csr_matrix(ndf)
            for cd, values in blocks:
                values = np.ascontiguousarray(values, dtype=float)
                collect_nodal_data(values, cd.connectivity, cd.id, ndf, res)
            return res

        # weights of the cells, normalized over the cells that have the field
        total = np.zeros(len(self), dtype=float)
        for cd, values in blocks:
            topo = cd.connectivity
            w = np.broadcast_to(cd._weight_volumes_()[:, None], topo.shape)
            np.add.at(total, topo, w)
            w = w.reshape(topo.shape + (1,) * (values.ndim - 2))
            np.add.at(res, topo, w * values)
        touched = total > 0
        res[touched] /= total[touched].reshape((-1,) + (1,) * (res.ndim - 1))
        return res
