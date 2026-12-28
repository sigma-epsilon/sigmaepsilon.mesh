from inspect import signature
from typing import (
    Union,
    MutableMapping,
    Iterable,
    Tuple,
    Any,
    ClassVar,
    Optional,
    Generic,
    Hashable,
    Callable,
)
from types import NoneType
from numbers import Number

import numpy as np
from numpy import ndarray

from sigmaepsilon.core import classproperty
from sigmaepsilon.math import (
    atleast1d,
    atleast2d,
    atleastnd,
    ascont,
)
from sigmaepsilon.math.linalg import ReferenceFrame
from sigmaepsilon.math.utils import to_range_1d
from sigmaepsilon.math.linalg.sparse import csr_matrix

from .._deprecation import (
    RenamedProperty,
    caller_stacklevel,
    deprecated_names,
    renamed_keyword,
    warn_change,
    warn_deprecated,
)
from ..typing import (
    PolyDataProtocol,
    PointDataProtocol,
    CellGeometryProtocol,
    PolyDataT,
    PointDataT,
)
from .akwrapper import AkWrapper, AwkwardLike
from .fields import FieldHost, FieldSpec
from .holder import id_property
from .frames import FrameStorage
from .meta import DataMeta
from ..space import PointCloud, CartesianFrame
from ..utils import (
    cell_centers_bulk,
    distribute_nodal_data_bulk,
    distribute_nodal_data_sparse,
)
from ..utils.utils import (
    jacobian_matrix_bulk,
    jacobian_matrix_bulk_1d,
    jacobian_det_bulk_1d,
    points_of_cells,
    pcoords_to_coords,
    pcoords_to_coords_1d,
    cells_coords,
    lengths_of_lines,
)
from ..utils.tet import (
    _pip_tet_bulk_knn_,
    _pip_tet_bulk_,
    _glob_to_nat_tet_bulk_,
    _glob_to_nat_tet_bulk_knn_,
    _pip_tet_bulk_nat_,
)
from ..utils.cells.utils import (
    _loc_to_glob_bulk_,
    _find_first_hits_,
    _find_first_hits_knn_,
    _ntet_to_loc_bulk_,
    cell_measures,
)
from ..utils.topology.topo import detach_mesh_bulk, rewire
from ..utils.topology.nodeorder import topology_to_vtk
from ..utils.topology import transform_topology
from ..utils.tri import _pip_tri_bulk_
from ..utils.knn import k_nearest_neighbours
from ..utils.space import index_of_closest_point, frames_of_lines, frames_of_surfaces
from ..utils.numint import Quadrature
from ..utils.master import (
    candidate_pairs,
    inside_master,
    master_domain,
    newton_to_master,
)
from ..vtkutils import mesh_to_UnstructuredGrid as mesh_to_vtk
from ..topoarray import TopologyArray
from ..config import __haspyvista__

if __haspyvista__:
    import pyvista as pv

IndexExpression = type(np.s_)  # numpy.lib.index_tricks was removed in NumPy 2
MapLike = Union[ndarray, MutableMapping]

__getattr__ = deprecated_names(
    __name__,
    {
        "PointDataLike": ("sigmaepsilon.mesh.typing", "PointDataT"),
        "PolyDataLike": ("sigmaepsilon.mesh.typing", "PolyDataT"),
    },
)


__all__ = ["CellData", "CellData1d", "CellData2d", "CellData3d"]


class CellData(Generic[PolyDataT, PointDataT], AkWrapper, metaclass=DataMeta):
    """
    Base class of all cell types. An instance is a block of cells of the same type:
    it holds the data of the cells (the connectivity, the frames and any other field
    with a value for every cell), and provides the operations on them.

    The core fields are the `connectivity` (the indices of the nodes of the cells),
    the `activity`, the global indices `id` and the nodal distribution factors `ndf`
    of the cells; 1d cells add the cross-sectional area `A` and 2d cells the thickness
    `t`. Any other field is a user field, stored in `data`; ``cd["name"]`` is a
    shortcut for ``cd.data["name"]``. See :mod:`~sigmaepsilon.mesh.data.fields`.

    The class itself has no cell type, and it is not intended to be used directly.
    Cell types derive from :class:`CellData1d`, :class:`CellData2d` or
    :class:`CellData3d`, and define the reference element with a nested `Geometry`
    class. See :mod:`sigmaepsilon.mesh.cells` for the cell types of the library.

    Parameters
    ----------
    topology: numpy.ndarray, Optional
        2d integer array of the indices of the nodes of the cells, stored as the
        field `connectivity`. It can also be the first positional argument, or be
        given as `connectivity`. Default is None.
    frames: numpy.ndarray or ReferenceFrame, Optional
        The frames of the cells, as the axes of one frame for all cells (shape
        ``(d, d)``), of one frame for every cell (shape ``(nE, d, d)``), or of
        ``k`` frames that `frame_index` picks from (shape ``(k, d, d)``). The
        rows of a frame are its axes in the ambient frame. The frames are fixed
        after construction. Without them, the cell type computes them when they
        are first needed: lines and surfaces get frames of their own, solids the
        frame of their points. Default is None.
    frame_index: numpy.ndarray, Optional
        For every cell, the index of its frame in `frames`, e.g. for 10⁵ beams with
        3 orientations. Each of the frames is stored once. Default is None.
    activity: numpy.ndarray or bool, Optional
        The activity of the cells, a bool for each of them or one for all.
    t: numpy.ndarray or float, Optional
        The thicknesses of the cells, one for each or one for all. Only for 2d cells.
        Default is None.
    A: numpy.ndarray or float, Optional
        The cross-sectional areas of the cells, one for each or one for all. Only for
        1d cells. Default is None.
    areas: numpy.ndarray or float, Optional
        Deprecated, use `A`.
    i: numpy.ndarray, Optional
        The (global) indices of the cells. Default is None.
    fields: dict, Optional
        Every value of this dictionary is added to the dataset, as the core field of
        the same name or as a user field. Default is `None`.
    pointdata: PointData, Optional
        The data of the points the topology refers to. It is set by the mesh the
        cells are added to. Default is None.
    container: PolyData, Optional
        The block of the mesh that holds the cells. It is set by the mesh the cells
        are added to. Default is None.
    wrap, db: awkward.Array or CellData, Optional
        Existing data to use instead of the arguments above. Default is None.
    topo: numpy.ndarray, Optional
        Deprecated, use `topology`.
    **kwargs: dict, Optional
        The core fields of the class by name, such as `t` of 2d cells. Every other
        NumPy array with a value for every cell is added as a user field.

    Examples
    --------
    >>> import numpy as np
    >>> from sigmaepsilon.mesh import PointData, PolyData
    >>> from sigmaepsilon.mesh.cells import Q4
    >>> x = np.array([[0.0, 0, 0], [2, 0, 0], [2, 1, 0], [0, 1, 0]])
    >>> cells = Q4(topology=np.array([[0, 1, 2, 3]]), t=0.5)
    >>> mesh = PolyData(PointData(x=x), cells)
    >>> float(round(cells.volume(), 6))
    1.0

    Any other field with a value for every cell can be attached to the cells:

    >>> cells["load"] = np.array([3.0])
    >>> "load" in cells
    True
    >>> list(cells.core), list(cells.data)
    (['connectivity', 't'], ['load'])

    The ids of the cells are not stored, they follow from the place of the block in its
    mesh:

    >>> cells.id.tolist()
    [0]

    See Also
    --------
    :class:`~sigmaepsilon.mesh.data.pointdata.PointData`
    :class:`~sigmaepsilon.mesh.data.polydata.PolyData`
    """

    label: ClassVar[Optional[str]] = None
    base_label: ClassVar[Optional[str]] = None
    Geometry: ClassVar[CellGeometryProtocol]

    # required number of spatial dimensions of the geometry, or None for any
    _geometry_dimension_: ClassVar[Optional[int]] = None

    class Schema:
        connectivity = FieldSpec(kind="array", location="cell", dtype="int64")
        activity = FieldSpec(kind="scalar", location="cell", dtype="bool")
        id = FieldSpec(kind="scalar", location="cell", dtype="int64")
        ndf = FieldSpec(kind="scalar", location="node", dtype="float64")

    _cell_data_ = True
    _primary_ = "connectivity"
    _legacy_aliases_ = {"nodes": "connectivity", "areas": "A"}
    # the internal names of the fields until 3.6, see `compat`
    _attr_map_ = {
        "nodes": "_topology",  # node indices
        "frames": "_frames",  # coordinate frames
        "ndf": "_ndf",  # nodal distribution factors
        "id": "_id",  # global indices of the cells
        "areas": "_areas",  # areas of 1d cells
        "t": "_t",  # thicknesses for 2d cells
        "activity": "_activity",  # activity of the cells
    }

    def __init_subclass__(cls, **kwargs) -> NoneType:
        super().__init_subclass__(**kwargs)
        geometry = getattr(cls, "Geometry", None)
        expected = cls._geometry_dimension_
        if geometry is None or expected is None:
            return
        dimension = getattr(geometry, "number_of_spatial_dimensions", None)
        if dimension is not None and dimension != expected:
            raise TypeError(
                f"{cls.__name__} derives from the base class of {expected}d cells, but "
                f"its geometry has {dimension} dimensions."
            )

    def __init__(
        self,
        *args,
        wrap: Optional[Union[AwkwardLike, "CellData", NoneType]] = None,
        topology: Optional[Union[ndarray, NoneType]] = None,
        fields: Optional[Union[dict, NoneType]] = None,
        activity: Optional[Union[ndarray, bool, NoneType]] = None,
        frames: Optional[Union[ndarray, ReferenceFrame, NoneType]] = None,
        frame_index: Optional[Union[ndarray, NoneType]] = None,
        areas: Optional[Union[ndarray, float, NoneType]] = None,
        db: Optional[Union[AwkwardLike, "CellData", NoneType]] = None,
        i: Optional[Union[ndarray, NoneType]] = None,
        pointdata: Optional[Union[PointDataT, NoneType]] = None,
        container: Optional[Union[PolyDataT, NoneType]] = None,
        topo: Optional[Union[ndarray, NoneType]] = None,
        connectivity: Optional[Union[ndarray, NoneType]] = None,
        **kwargs,
    ):
        topology = renamed_keyword(self, "topo", topo, "topology", topology)
        if topology is not None and connectivity is not None:
            raise TypeError("Use one of 'topology' and 'connectivity'.")
        if connectivity is None:
            connectivity = topology
        if areas is not None:
            kwargs["A"] = renamed_keyword(self, "areas", areas, "A", kwargs.get("A"))

        self._pointdata = pointdata
        self._container = container

        if db is not None:
            wrap = db

        if wrap is not None:
            self._legacy_load(wrap)
        else:
            if len(args) > 0 and isinstance(args[0], ndarray):
                connectivity = args[0]

            if isinstance(connectivity, ndarray):
                self.connectivity = connectivity

            if activity is not None:
                self.activity = activity

            if isinstance(i, ndarray):
                self.id = i  # deprecated, warns

            ids = kwargs.pop("id", None)
            core = type(self).Schema.fields()
            for name in [k for k in kwargs if k in core]:
                self.core.set(name, kwargs.pop(name))
            if ids is not None:
                self.id = ids  # deprecated, warns

            fields = {} if fields is None else dict(fields)
            if self.has_connectivity:
                N = len(self)
                for k, v in kwargs.items():
                    if isinstance(v, ndarray) and v.shape[0] == N:
                        fields.setdefault(k, v)

            for k, v in fields.items():
                self._write_any(k, v)

        if frame_index is not None and frames is None:
            raise TypeError("'frame_index' needs the 'frames' it picks from.")
        if frames is not None and self._store.n_items is not None:
            if isinstance(frames, (ReferenceFrame, ndarray)):
                self._set_frames_(frames, index=frame_index)
            else:
                raise TypeError(
                    "'frames' must be a NumPy array, or a "
                    "sigmaepsilon.math.linalg.ReferenceFrame instance."
                )

        self._apply_defaults()

    def _field_host(self) -> FieldHost:
        store = self._store
        nodes = None
        if store.has_value("connectivity", True):
            connectivity = store.read("connectivity", True, resolve=False)
            if connectivity.ndim == 2:
                nodes = connectivity.shape[1]
        geometry = getattr(type(self), "Geometry", None)
        if nodes is None and geometry is not None:
            nodes = getattr(geometry, "number_of_nodes", None)
        master_dim = getattr(geometry, "number_of_spatial_dimensions", None)
        return FieldHost(
            n_items=store.n_items or 0,
            cell_data=True,
            nodes_per_cell=nodes,
            master_dim=master_dim,
        )

    def __getstate__(self) -> dict:
        # the container is left out, it is set by the container itself
        state = super().__getstate__()
        state["_container"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        state = dict(state)
        frames = state.get("_frames_")
        super().__setstate__(state)
        if isinstance(frames, ndarray):  # pickled by 3.7
            self._set_frames_(frames)

    def __copy__(self) -> "CellData":
        result = super().__copy__()
        result._container = None
        return result

    @property
    def db(self) -> "CellData":
        """
        Deprecated, returns the instance itself. Until version 3.6 the data was held
        by a separate object.
        """
        warn_deprecated("CellData.db", "CellData")
        return self

    @db.setter
    def db(self, value: Union[AwkwardLike, "CellData"]) -> None:
        warn_deprecated("CellData.db")
        self._legacy_load(value)

    @property
    def pointdata(self) -> PointDataT:
        """
        Returns the hosting point database. This is what
        the topology of the cells are referring to.
        """
        return self._pointdata

    @pointdata.setter
    def pointdata(self, value: PointDataT) -> None:
        """
        Sets the hosting point database. This is what
        the topology of the cells are referring to.
        """
        if value is not None:
            if not isinstance(value, PointDataProtocol):
                raise TypeError("'value' must be a PointData instance")
        self._pointdata = value

    @property
    def pd(self) -> PointDataT:
        """
        Deprecated, use :attr:`pointdata`.
        """
        warn_deprecated("CellData.pd", "CellData.pointdata")
        return self.pointdata

    @pd.setter
    def pd(self, value: PointDataT) -> None:
        warn_deprecated("CellData.pd", "CellData.pointdata")
        self.pointdata = value

    @classproperty
    def _dbkey_nodes_(cls) -> str:
        warn_deprecated(f"{cls.__name__}._dbkey_nodes_", f"{cls.__name__}.connectivity")
        return cls._attr_map_["nodes"]

    @classproperty
    def _dbkey_frames_(cls) -> str:
        warn_deprecated(f"{cls.__name__}._dbkey_frames_", f"{cls.__name__}.frames")
        return cls._attr_map_["frames"]

    @classproperty
    def _dbkey_areas_(cls) -> str:
        warn_deprecated(f"{cls.__name__}._dbkey_areas_", f"{cls.__name__}.A")
        return cls._attr_map_["areas"]

    @classproperty
    def _dbkey_thickness_(cls) -> str:
        warn_deprecated(f"{cls.__name__}._dbkey_thickness_", f"{cls.__name__}.t")
        return cls._attr_map_["t"]

    @classproperty
    def _dbkey_activity_(cls) -> str:
        warn_deprecated(f"{cls.__name__}._dbkey_activity_", f"{cls.__name__}.activity")
        return cls._attr_map_["activity"]

    @classproperty
    def _dbkey_ndf_(cls) -> str:
        warn_deprecated(f"{cls.__name__}._dbkey_ndf_", f"{cls.__name__}.ndf")
        return cls._attr_map_["ndf"]

    @classproperty
    def _dbkey_id_(cls) -> str:
        warn_deprecated(f"{cls.__name__}._dbkey_id_", f"{cls.__name__}.id")
        return cls._attr_map_["id"]

    @property
    def has_connectivity(self) -> bool:
        """`True` if the connectivity of the cells is set."""
        return self._store.has_value("connectivity", True)

    @property
    def has_nodes(self) -> bool:
        """Deprecated, use :attr:`has_connectivity`."""
        warn_deprecated("CellData.has_nodes", "CellData.has_connectivity")
        return self.has_connectivity

    id = id_property("cells")

    @property
    def has_id(self) -> bool:
        """`True` if the cells have global ids: they are in a mesh, or were given."""
        return self._store.has_value("id", True) or self._computed_id_() is not None

    @property
    def has_frames(self) -> bool:
        """`True` if the frames of the cells are set."""
        return self._frames_ is not None

    @property
    def has_thickness(self) -> bool:
        """`True` if the thicknesses of the cells are set, only for 2d cells."""
        return self._store.has_value("t", True)

    @property
    def has_areas(self) -> bool:
        """`True` if the cross-sectional areas of the cells are set, only for 1d cells."""
        return self._store.has_value("A", True)

    nodes = RenamedProperty("connectivity")

    @property
    def frames(self) -> ndarray:
        """
        Returns the frames of the cells as a read-only 3d NumPy float array of shape
        ``(nE, d, d)``, whose first axis runs along the cells of the block. The rows
        of a frame are its axes in the ambient frame. If the frames are not set, the
        cell type computes them and stores them first.

        The frames are stored in the form they were given in (one frame for all the
        cells, one for every cell, or a few that the cells pick from), and the array
        is a view of them where it can be: write to a copy, not to the result.
        ``ReferenceFrame(cd.frames)`` returns them as a frame object.
        """
        storage = self._stored_frames_()
        return None if storage is None else storage.expand()

    @frames.setter
    def frames(self, value: Union[ReferenceFrame, ndarray]) -> None:
        """
        Sets the frames of the cells. Deprecated: the frames are fixed after
        construction from 4.0 on, give them to the constructor.
        """
        cls = type(self).__name__
        warn_change(
            f"Setting `{cls}.frames` after construction is deprecated; it is removed "
            f"in 4.0, where the frames of the cells are fixed. Give them to the "
            f"constructor, `{cls}(..., frames=...)`",
            DeprecationWarning,
            stacklevel=caller_stacklevel(),
        )
        self._set_frames_(value)

    def _set_frames_(
        self,
        value: Union[ReferenceFrame, ndarray, FrameStorage],
        index: Optional[ndarray] = None,
    ) -> None:
        """Stores the frames of the cells, in the form they are given in."""
        self._frames_ = FrameStorage.from_value(value, len(self), index=index)

    def _default_frames_(self) -> Optional[Union[ndarray, ReferenceFrame]]:
        """
        Returns the frames of cells created without them, or None if the cell type
        has none. Lines and surfaces get frames of their own, solids the frame of the
        point cloud. Cell types with other frames override this method.
        """
        if not hasattr(self, "Geometry"):
            return None
        if (nD := self.Geometry.number_of_spatial_dimensions) == 1:
            return frames_of_lines(self.source_coords(), self.topology().to_numpy())
        elif nD == 2:
            return frames_of_surfaces(self.source_coords(), self.topology().to_numpy())
        elif nD == 3:
            return self.source_frame()
        else:  # pragma: no cover
            raise TypeError(
                "Invalid Geometry class. The 'number of spatial dimensions'"
                " must be 1, 2 or 3."
            )

    def _frame_storage_(self) -> Optional[FrameStorage]:
        """
        Returns the stored frames, computed first if they are not set. Kernels read
        this instead of :attr:`frames`, so the frames are not expanded.
        """
        if self._frames_ is None and type(self).frames.fget is not _frames_getter:
            # a subclass of 3.6 that computes its frames in the property
            self.frames
        return self._stored_frames_()

    def _stored_frames_(self) -> Optional[FrameStorage]:
        if self._frames_ is None:
            default = self._default_frames_()
            if default is not None:
                self._set_frames_(default)
        return self._frames_

    def set_nodal_distribution_factors(self, factors: ndarray, key: str = None) -> None:
        """
        Sets nodal distribution factors.

        Parameters
        ----------
        factors: numpy.ndarray
            A float array with one row per cell and one column per node of the
            cells. The rows either belong to the cells of the block, or to all the
            cells of the mesh. In the latter case, the rows of the block are
            selected using the global indices of its cells.
        key: str, Optional
            The name of the field that stores the values, as in :attr:`fields`. This
            makes you able to use more nodal distribution strategies in one model.
            If not specified, the values are stored in :attr:`ndf`.
        """
        if len(factors) != len(self):
            factors = factors[self.id]
        if key is None:
            self.ndf = factors
        else:
            self._write_field(key, factors)

    @property
    def container(self) -> PolyDataT:
        """
        Returns the container of the block.
        """
        return self._container

    @container.setter
    def container(self, value: PolyDataT) -> None:
        """
        Sets the container of the block.
        """
        if not isinstance(value, PolyDataProtocol):
            raise TypeError("'value' must be a PolyData instance")
        self._container = value

    def root(self) -> PolyDataT:
        """
        Returns the top level container of the model the block is
        the part of.
        """
        c = self.container
        return None if c is None else c.root

    def source(self) -> PolyDataT:
        """
        Retruns the source of the cells. This is the PolyData block
        that stores the PointData object the topology of the cells
        are referring to.
        """
        c = self.container
        return None if c is None else c.source()

    def pull(
        self, data: Union[str, ndarray], ndf: Union[ndarray, csr_matrix] = None
    ) -> ndarray:
        """
        Distributes a field of the points to the nodes of the cells. The values are
        either copied or scaled by nodal distribution factors.

        Parameters
        ----------
        data: str or numpy.ndarray
            The name of a field of the point data the topology of the block refers
            to, or a NumPy array with one row per point.
        ndf: numpy.ndarray or csr_matrix, Optional
            The nodal distribution factors, which are the shares of the nodal values
            that the cells get. They are given either for the nodes of every cell, as
            an array of the same shape as the topology, or as a sparse matrix. By
            default every cell gets the full values, which is a copy.

        Returns
        -------
        numpy.ndarray
            An array of shape (nE, nNE, nX) for a field with one number per point,
            where nE is the number of cells, nNE the number of nodes per cell and
            nX = 1, or (nE, nNE, ...) with the component axes of the field.

        Examples
        --------
        >>> import numpy as np
        >>> from sigmaepsilon.mesh import PolyData, PointData, grid
        >>> from sigmaepsilon.mesh.space import CartesianFrame
        >>> from sigmaepsilon.mesh.cells import H8
        >>> frame = CartesianFrame(dim=3)
        >>> coords, topo = grid(size=(2, 1, 1), shape=(2, 1, 1), eshape="H8")
        >>> mesh = PolyData(PointData(x=coords, frame=frame), H8(topology=topo, frames=frame))
        >>> mesh.pointdata["temperature"] = coords[:, 0]
        >>> mesh.celldata.pull("temperature").shape
        (2, 8, 1)
        >>> mesh.pointdata["velocity"] = np.zeros((len(coords), 3))
        >>> mesh.celldata.pull("velocity").shape
        (2, 8, 3)

        See Also
        --------
        :func:`~sigmaepsilon.mesh.data.pointdata.PointData.pull`
        :func:`~sigmaepsilon.mesh.utils.utils.distribute_nodal_data_bulk`
        :func:`~sigmaepsilon.mesh.utils.utils.distribute_nodal_data_sparse`
        """
        if isinstance(data, str):
            pd = (
                self.pointdata
                if self.pointdata is not None
                else self.source().pointdata
            )
            nodal_data = np.asarray(pd._read_field(data))
        elif isinstance(data, ndarray):
            nodal_data = data
        else:
            raise TypeError(
                f"'data' must be a string or a NumPy array, got {type(data).__name__}"
            )
        topo = self.connectivity
        nE, nNE = topo.shape
        components = nodal_data.shape[1:] if nodal_data.ndim > 1 else (1,)
        nodal_data = np.ascontiguousarray(nodal_data, dtype=float).reshape(
            len(nodal_data), -1
        )
        if ndf is None:
            ndf = np.ones_like(topo).astype(float)
        if isinstance(ndf, ndarray):
            d = distribute_nodal_data_bulk(nodal_data, topo, ndf)
        else:
            d = distribute_nodal_data_sparse(nodal_data, topo, self.id, ndf)
        return d.reshape((nE, nNE) + tuple(components))

    def _nodal_values_(self, key: str) -> ndarray | None:
        """
        The values of a field at the nodes of the cells, of shape (nE, nNE, ...), or
        None if the block has no such field. A field with location ``"cell"`` has the
        same value at every node of a cell.
        """
        try:
            name = self._export_key(key)
        except KeyError:
            return None
        values = np.asarray(self._export_read(name))
        spec = self._export_spec(name)
        location = "cell" if spec is None else spec.location
        nNE = self.connectivity.shape[1]
        if location == "master":
            raise NotImplementedError(
                f"The field {key!r} of `{type(self).__name__}` has values at sample "
                'points (location="master"); only fields with location "cell" or '
                '"node" can be pulled to the points'
            )
        if location == "node":
            return values
        if values.ndim > 1 and values.shape[1] == nNE:
            warn_change(
                f"Pulling the field {key!r} of `{type(self).__name__}`, which has one "
                f"value of shape {values.shape[1:]} per cell, takes its values as the "
                f"values at the {nNE} nodes of the cells, as in 3.6; store values at "
                f'the nodes with `data.set({key!r}, values, location="node")`. '
                'From 4.0 a field with location "cell" is pulled as one value per '
                "cell",
                FutureWarning,
                stacklevel=caller_stacklevel(),
            )
            return values
        return np.repeat(values[:, None], nNE, axis=1)

    def _get_cell_slicer(
        self, cells: Optional[Union[int, Iterable[int]]] = None
    ) -> Union[Iterable[int], IndexExpression]:
        if isinstance(cells, Iterable):
            cells = atleast1d(cells)
            conds = np.isin(cells, self.id)
            cells = atleast1d(cells[conds])
            assert (  # nosec B101
                len(cells) > 0
            ), "Length of cells is zero. At least one cell must be requested"
        else:
            cells = np.s_[:]
        return cells

    def _get_points_and_range(
        self,
        points: Optional[Union[None, Iterable[Number]]] = None,
        rng: Optional[Union[None, Iterable[Number]]] = None,
    ) -> Tuple[ndarray, ndarray]:
        """
        Returns the points and the domain in which they are defined.
        Currently the range is only a matter of interest for 1d cells. Then,
        the points are returned in the range [-1, 1]. In the future it is planned
        to make the target range a parameter of the function.
        """
        nDIM = self.Geometry.number_of_spatial_dimensions
        if nDIM == 1:
            if points is None:
                points = np.array(self.Geometry.master_coordinates()).flatten()
                rng = [-1, 1]
            else:
                points = atleast1d(np.array(points))
                rng = np.array([-1, 1]) if rng is None else np.array(rng)
            points = to_range_1d(points, source=rng, target=[-1, 1]).flatten()
            rng = [-1, 1]
        else:
            if points is None:
                points = np.array(self.Geometry.master_coordinates())

        points, rng = np.array(points, dtype=float), np.array(rng, dtype=float)

        if nDIM > 1:
            points = atleastnd(points, 2, front=True)

        return points, rng

    def _parse_gauss_data(self, quad_dict: dict, key: Hashable) -> Iterable[Quadrature]:
        value: Union[Callable, str, dict] = quad_dict[key]

        if isinstance(value, Callable):
            qpos, qweight = value()
            quad = Quadrature(x=qpos, w=qweight)
            yield quad
        elif isinstance(value, str):
            for v in self._parse_gauss_data(quad_dict, value):
                yield v
        else:
            qpos, qweight = value
            quad = Quadrature(x=qpos, w=qweight)
            yield quad

    def to_triangles(self) -> ndarray:
        """
        Returns the topology as a collection of T3 triangles, represented
        as a 2d NumPy integer array, where the first axis runs along the
        triangles, and the second along the nodes.

        Only for 2d cells.
        """
        if self.Geometry.number_of_spatial_dimensions == 2:
            t = self.topology().to_numpy()
            return transform_topology(t, self.Geometry.trimap())
        else:
            raise NotImplementedError("This is only for 2d cells")

    def to_tetrahedra(self, flatten: Optional[bool] = True) -> ndarray:
        """
        Returns the topology as a collection of TET4 tetrahedra, represented
        as a 2d NumPy integer array, where the first axis runs along the
        tetrahedra, and the second along the nodes.

        Only for 3d cells.

        Parameters
        ----------
        flatten: bool, Optional
            If True, the topology is returned as a 2d array. If False, the
            length of the first axis equals the number of cells in the block,
            the length of the second axis equals the number of tetrahedra per
            cell.
        """
        if self.Geometry.number_of_spatial_dimensions == 3:
            t = self.topology().to_numpy()
            tetmap = self.Geometry.tetmap()
            tetra = transform_topology(t, tetmap)
            if flatten:
                return tetra
            else:
                nE = len(t)
                nT = len(tetmap)
                return tetra.reshape((nE, nT, 4))
        else:
            raise NotImplementedError("This is only for 3d cells")

    def to_simplices(self) -> Tuple[ndarray]:
        """
        Returns the cells of the block, refactorized into simplices. For cells
        of dimension 2, the returned 2d NumPy integer array represents 3-noded
        triangles, for 3d cells it is a collection of 4-noded tetrahedra.
        """
        NDIM: int = self.Geometry.number_of_spatial_dimensions
        if NDIM == 1:
            raise NotImplementedError
        elif NDIM == 2:
            return self.to_triangles()
        elif NDIM == 3:
            return self.to_tetrahedra()
        else:
            raise NotImplementedError

    def jacobian_matrix(
        self,
        *,
        pcoords: Optional[Union[Iterable[float], None]] = None,
        dshp: Optional[Union[ndarray, None]] = None,
        **kwargs,
    ) -> ndarray:
        """
        Returns the jacobian matrices of the cells in the block. The evaluation
        of the matrix is governed by the inputs in the following way:
        - if `dshp` is provided, it must be a matrix of shape function derivatives
          evaluated at the desired locations
        - the desired locations are specified through `pcoords`

        Parameters
        ----------
        pcoords: Iterable[float], Optional
            Locations of the evaluation points.
        dshp: numpy.ndarray, Optional
            3d array of shape function derivatives for the master cell,
            evaluated at some points. The array must have a shape of
            (nG, nNE, nD), where nG, nNE and nD are the number of evaluation
            points, nodes per cell and spatial dimensions.

        Returns
        -------
        numpy.ndarray
            A 4d array of shape (nE, nP, nD, nD), where nE, nP and nD
            are the number of elements, evaluation points and spatial
            dimensions. The number of evaluation points in the output
            is governed by the parameter 'dshp' or 'pcoords'.

        Note
        ----
        For 1d cells, the returned array is also 4 dimensional, with the last two
        axes being dummy.
        """
        ecoords = kwargs.get("_ec", self.local_coordinates())

        if dshp is None:
            x = (
                np.array(pcoords)
                if pcoords is not None
                else self.Geometry.master_coordinates()
            )
            dshp = self.Geometry.shape_function_derivatives(x)

        if self.Geometry.number_of_spatial_dimensions == 1:
            return jacobian_matrix_bulk_1d(dshp, ecoords)
        else:
            return jacobian_matrix_bulk(dshp, ecoords)

    def jacobian(
        self, *, jac: Optional[Union[ndarray, None]] = None, **kwargs
    ) -> Union[float, ndarray]:
        """
        Returns the jacobian determinant for one or more cells.

        Parameters
        ----------
        jac: numpy.ndarray, Optional
            One or more Jacobian matrices. Default is None.
        **kwargs: dict
            Forwarded to :func:`jacobian_matrix` if the jacobian
            is not provided by the parameter 'jac'.

        Returns
        -------
        float or numpy.ndarray
            Value of the Jacobian for one or more cells.

        See Also
        --------
        :func:`jacobian_matrix`
        """
        if jac is None:
            jac = self.jacobian_matrix(**kwargs)

        if self.Geometry.number_of_spatial_dimensions == 1:
            return jacobian_det_bulk_1d(jac)
        else:
            return np.linalg.det(jac)

    def flip(self) -> "CellData":
        """
        Reverse the order of nodes of the topology.
        """
        topo = self.topology().to_numpy()
        self.connectivity = np.flip(topo, axis=1)
        return self

    def measures(self, *args, **kwargs) -> ndarray:
        """
        Returns generalized measures for each cell in the block.
        The generalized measure is length for 1d cells,
        area for 2d cells and volume for 3d cells.
        """
        NDIM: int = self.Geometry.number_of_spatial_dimensions
        if NDIM == 1:
            return self.lengths()
        elif NDIM == 2:
            return self.areas()
        elif NDIM == 3:
            return self.volumes()
        else:
            raise NotImplementedError

    def measure(self, *args, **kwargs) -> float:
        """
        Returns the net generalized measure for the cells in the
        block. The generalized measure is length for 1d cells,
        area for 2d cells and volume for 3d cells.
        """
        return np.sum(self.measures(*args, **kwargs))

    def thickness(self) -> ndarray:
        """
        Returns the thicknesses of the cells. Only for 2d cells.

        The thickness is read from the cells, then from the attribute `t` of the
        configuration of their block (`block.config.attrs.t`), which cascades from
        the blocks above. Without a thickness, it raises a `ValueError`.

        Example
        -------
        >>> from sigmaepsilon.mesh import PolyData, PointData
        >>> from sigmaepsilon.mesh.cells import Q4
        >>> from sigmaepsilon.mesh.grid import grid
        >>> coords, topo = grid(size=(1, 1), shape=(2, 2), eshape="Q4")
        >>> mesh = PolyData(pointdata=PointData(x=coords))
        >>> mesh["plate"] = PolyData(celldata=Q4(topology=topo))
        >>> mesh.config.attrs.t = 0.012
        >>> mesh["plate"].celldata.thickness()
        array([0.012, 0.012, 0.012, 0.012])
        """
        if self.Geometry.number_of_spatial_dimensions == 2:
            return self._volume_input_("t", "thickness")
        else:
            raise NotImplementedError("This is only for 2d cells")

    def _volume_input_value_(self, name: str) -> ndarray | NoneType:
        """
        The values of a volume input (`t` of 2d cells, `A` of 1d cells): the field
        of the cells, else the attribute of the configuration, which cascades, or
        ``None`` if neither is set.
        """
        if self._store.has_value(name, True):
            return getattr(self, name)
        container = self.__dict__.get("_container")
        if container is None:
            return None
        value = container._resolved_attr_(name)
        if value is None:
            return None
        return np.full(len(self), value, dtype=float)

    def _volume_input_(self, name: str, what: str) -> ndarray:
        values = self._volume_input_value_(name)
        if values is not None:
            return values
        container = self.__dict__.get("_container")
        address = None if container is None else container.address
        where = f"block {list(address)}" if address else "the root block"
        if container is None:
            where = "a block outside of a mesh"
        raise ValueError(
            f"The {self.label} cells of {where} have no {what} {name!r}. Set it on "
            f"the cells, e.g. `cells.{name} = 1.0`, or on the configuration of their "
            f"block or of a block above it, e.g. `block.config.attrs.{name} = 1.0`."
        )

    def length(self) -> float:
        """
        Returns the total length of the cells in the block.
        """
        if self.Geometry.number_of_spatial_dimensions == 1:
            return np.sum(self.lengths())
        else:
            raise NotImplementedError("This is only for 1d cells")

    def lengths(self) -> ndarray:
        """
        Returns the lengths as a NumPy array.
        """
        if self.Geometry.number_of_spatial_dimensions == 1:
            coords = self.container.source().coords()
            topo = self.topology().to_numpy()
            return lengths_of_lines(coords, topo)
        else:
            raise NotImplementedError("This is only for 1d cells")

    def area(self, *args, **kwargs) -> float:
        """
        Returns the total area of the cells in the database.
        Only for 2d entities.
        """
        if self.Geometry.number_of_spatial_dimensions == 2:
            return np.sum(self.areas(*args, **kwargs))
        else:
            raise NotImplementedError("This is only for 2d cells")

    def areas(self, *args, **kwargs) -> ndarray:
        """
        Returns the areas of the individuall cells in the database as
        a 1d float NumPy array.

        Note
        ----
        For 1d cells, the cross-sectional areas `A` are returned: from the cells, or
        from the attribute `A` of the configuration of their block
        (`block.config.attrs.A`), which cascades from the blocks above. Without
        them, it raises a `ValueError`.
        """
        NDIM: int = self.Geometry.number_of_spatial_dimensions
        if NDIM == 1:
            return self._volume_input_("A", "cross-sectional area")
        elif NDIM == 2:
            coords = self.source_coords()
            topo = self.topology().to_numpy()
            ecoords = cells_coords(coords[:, :2], topo)
            quad: Quadrature = next(
                self._parse_gauss_data(self.Geometry.quadrature, "geometry")
            )
            dshp = self.Geometry.shape_function_derivatives(quad.pos)
            return cell_measures(ecoords, dshp, quad.weight)
        else:
            raise NotImplementedError("This is only for 2d cells")

    def volume(self, *args, **kwargs) -> float:
        """
        Returns the volume of the cells in the database.
        """
        return np.sum(self.volumes(*args, **kwargs))

    def volumes(self, *args, **kwargs) -> ndarray:
        """
        Returns the volumes of the cells in the database.
        """
        NDIM: int = self.Geometry.number_of_spatial_dimensions
        if NDIM == 1:
            return self.lengths() * self.areas()
        elif NDIM == 2:
            areas = self.areas()
            t = self.thickness()
            return areas * t
        elif NDIM == 3:
            coords = self.source_coords()
            topo = self.topology().to_numpy()
            ecoords = cells_coords(coords, topo)
            quad: Quadrature = next(
                self._parse_gauss_data(self.Geometry.quadrature, "geometry")
            )
            dshp = self.Geometry.shape_function_derivatives(quad.pos)
            return cell_measures(ecoords, dshp, quad.weight)
        else:  # pragma: no cover
            raise NotImplementedError

    def _weight_volumes_(self) -> ndarray:
        """
        The volumes of the cells as weights: the measures of the cells where the
        thickness or the cross-sectional area is missing, without a warning.
        """
        NDIM: int = self.Geometry.number_of_spatial_dimensions
        name = {1: "A", 2: "t"}.get(NDIM)
        missing = name is not None and self._volume_input_value_(name) is None
        return self.measures() if missing else self.volumes()

    def source_points(self) -> PointCloud:
        """
        Returns the hosting pointcloud.
        """
        return self.container.source().points()

    def source_coords(self) -> ndarray:
        """
        Returns the coordinates of the hosting pointcloud.
        """
        if self.pointdata is not None:
            coords = self.pointdata.x
        else:
            coords = self.source().coords()
        return coords

    def source_frame(self) -> ReferenceFrame:
        """
        Returns the frame of the hosting pointcloud.
        """
        return self.source().frame

    def points_of_cells(
        self,
        *,
        points: Optional[Union[float, Iterable, None]] = None,
        cells: Optional[Union[int, Iterable, None]] = None,
        rng: Optional[Union[Iterable, None]] = None,
    ) -> ndarray:
        """
        Returns the points of selected cells as a NumPy array. The returned
        array is three dimensional with a shape of (nE, nNE, nD), where `nE` is
        the number of cells in the block, `nNE` is the number of nodes per cell or
        the number of the points (if 'points' is specified) and nD stands for the
        number of spatial dimensions.

        Parameters
        ----------
        points: Optional[Union[float, Iterable, None]]
            Points defined in the domain of the master cell. If specified, global
            coordinates for each cell are calculated and returned for each cell.
            Default is `None`, in which case the locations of the nodes of the cells
            are used.
        cells: Optional[Union[int, Iterable, None]]
            BLock-local indices of the cells of interest, or `None` if all of the
            cells in the block are of interest. Default is `None`.
        rng: Optional[Union[Iterable, None]]
            For 1d cells only, it is possible to provide an iterable of length 2
            as an interval (or range) in which the argument `points` is to be understood.
            Default is `None`, in which case the `points` are expected in the range [-1, 1].
        """
        cells = self._get_cell_slicer(cells)

        NDIM: int = self.Geometry.number_of_spatial_dimensions
        coords = self.source_coords()
        topo = self.topology().to_numpy()[cells]
        ecoords = points_of_cells(coords, topo, centralize=False)

        if points is None:
            return ecoords

        points, rng = self._get_points_and_range(points, rng)

        if NDIM == 1:
            points = to_range_1d(points, source=rng, target=[0, 1]).flatten()
            res = pcoords_to_coords_1d(points, ecoords)  # (nE * nP, nD)
            nE = ecoords.shape[0]
            nP = points.shape[0]
            res = res.reshape((nE, nP, res.shape[-1]))  # (nE, nP, nD)
            return res
        else:
            shp = self.Geometry.shape_function_values(points)
            if shp.ndim == 3:  # variable metric cells
                shp = shp[cells]
            return pcoords_to_coords(points, ecoords, shp)  # (nE, nP, nD)

    def local_coordinates(
        self, *, target: Optional[Union[str, CartesianFrame, None]] = None
    ) -> ndarray:
        """
        Returns local coordinates of the cells as a 3d float NumPy array.
        The returned array is three dimensional with a shape of (nE, nNE, 2),
        where `nE` is the number of cells in the block, `nNE` is the number of
        nodes per cell and 2 stands for the 2 spatial dimensions. The coordinates
        are centralized to the centers for each cell.

        Parameters
        ----------
        target: CartesianFrame, Optional
            A target frame. If provided, coordinates are returned in
            this frame, otherwise they are returned in the local frames
            of the cells. Default is None.
        """
        if isinstance(target, CartesianFrame):
            axes, index = target.show(), None
        else:
            storage = self._frame_storage_()
            axes, index = storage.axes, storage.index

        topo = self.topology().to_numpy()
        coords = self.source_coords()
        centers = self.loc_to_glob(self.Geometry.master_center())
        res = points_of_cells(
            coords,
            topo,
            local_axes=axes,
            frame_index=index,
            centralize=True,
            centers=centers,
        )

        if self.Geometry.number_of_spatial_dimensions == 2:
            return ascont(res[:, :, :2])
        else:
            return res

    def coords(self, *args, **kwargs) -> ndarray:
        """
        Alias for :func:`points_of_cells`, all arguments are forwarded.
        """
        return self.points_of_cells(*args, **kwargs)

    def topology(self) -> TopologyArray | None:
        """
        Returns the numerical representation of the topology of
        the cells as either a :class:`~sigmaepsilon.mesh.topoarray.TopologyArray`
        or `None` if the topology is not specified yet.
        """
        if self.has_connectivity:
            return TopologyArray(self.connectivity)
        else:  # pragma: no cover
            return None

    def rewire(
        self,
        imap: Optional[Union[MapLike, None]] = None,
        invert: Optional[bool] = False,
    ) -> "CellData":
        """
        Rewires the topology of the block according to the mapping
        described by the argument `imap`. The mapping of the j-th node
        of the i-th cell happens the following way:

        topology_new[i, j] = imap[topology_old[i, j]]

        The object is returned for continuation.

        Parameters
        ----------
        imap: MapLike, Optional
            Mapping from old to new node indices (global to local).
        invert: bool, Optional
            If `True` the argument `imap` describes a local to global
            mapping and an inversion takes place. In this case,
            `imap` must be a `numpy` array. Default is False.
        """
        if imap is None:
            imap = self.source().pointdata.id
        topo = self.topology().to_array().astype(int)
        topo = rewire(topo, imap, invert=invert).astype(int)
        self.connectivity = topo
        return self

    def glob_to_loc(self, x: Union[Iterable, ndarray]) -> ndarray:
        """
        Returns the local coordinates of the input points for each
        cell in the block. The input 'x' can describe a single (1d array),
        or several positions at once (2d array).

        Notes
        -----
        This function is useful when detecting if two bodies touch each other or not,
        and if they do, where.

        Parameters
        ----------
        x: Iterable or numpy.ndarray
            A single point in 3d space as an 1d array, or a collection of points
            as a 2d array.

        Returns
        -------
        numpy.ndarray
            A NumPy array of shape (nE, nP, nD), where nP is the number of points in 'x',
            nE is the number of cells in the block and nD is the number of spatial dimensions.
        """
        raise NotImplementedError

    def loc_to_glob(
        self, x: Union[Iterable, ndarray], ec: Optional[Union[ndarray, None]] = None
    ) -> ndarray:
        """
        Returns the global coordinates of the input points for each
        cell in the block. The input 'x' can describe a single (1d array),
        or several local positions at once (2d array).

        Notes
        -----
        This function is useful when detecting if two bodies touch each other or not,
        and if they do, where.

        Parameters
        ----------
        x: Iterable or numpy.ndarray
            A single point as an 1d array, or a collection of points
            as a 2d array.
        ec: numpy.ndarray, Optional
            Element coordinates as a 3d array of shape (nE, nNE, nD).
            Default is None, in which case the global coordinates of the
            cells are used.

        Returns
        -------
        numpy.ndarray
            A NumPy array of shape (nE, nP, nD), where nP is the number of points in 'x',
            nE is the number of cells in the block and nD is the number of spatial dimensions.
        """
        nD = self.Geometry.number_of_spatial_dimensions
        if nD > 1:
            x = atleast2d(x, front=True)
        shp = self.Geometry.shape_function_values(x)  # (nP, nNE)
        if ec is None:
            ec = self.points_of_cells()
        return _loc_to_glob_bulk_(shp, ec)

    def pip(
        self,
        x: Union[Iterable, ndarray],
        tol: float = 1e-12,
        lazy: bool = True,
        k: int = 4,
    ) -> Union[bool, ndarray]:
        """
        Returns an 1d boolean integer array that tells if the points specified by 'x'
        are included in any of the cells in the block.

        Parameters
        ----------
        x: Iterable or numpy.ndarray
            The coordinates of the points that we want to investigate.
        tol: float, Optional
            Floating point tolerance for detecting boundaries. Default is 1e-12.
        lazy: bool, Optional
            If False, the ckeck is performed for all cells in the block. If True,
            it is used in combination with parameter 'k' and the check is only performed
            for the k nearest neighbours of the input points. Default is True.
        k: int, Optional
            The number of neighbours for the case when 'lazy' is true. Default is 4.

        Returns
        -------
        bool or numpy.ndarray
            A single or NumPy array of booleans for every input point.
        """
        NDIM: int = self.Geometry.number_of_spatial_dimensions
        if NDIM == 2:
            x = atleast2d(x, front=True)
            coords = self.source_coords()
            topo = self.to_triangles()
            ecoords = points_of_cells(coords, topo, centralize=False)
            if lazy:
                raise NotImplementedError
            else:
                pips = _pip_tri_bulk_(x, ecoords, tol)
            return np.squeeze(np.any(pips, axis=1))
        elif NDIM == 3:
            x = atleast2d(x, front=True)
            coords = self.source_coords()
            topo = self.to_tetrahedra(flatten=True)
            ecoords = points_of_cells(coords, topo, centralize=False)
            if lazy:
                centers = cell_centers_bulk(coords, topo)
                k = min(k, len(centers))
                knn = k_nearest_neighbours(centers, x, k=k)
                pips = _pip_tet_bulk_knn_(x, ecoords, knn, tol)
            else:
                pips = _pip_tet_bulk_(x, ecoords, tol)
            return np.squeeze(np.any(pips, axis=1))
        else:
            raise NotImplementedError

    def locate(
        self,
        x: Union[Iterable, ndarray],
        lazy: bool = True,
        tol: float = 1e-12,
        k: int = 4,
    ) -> Tuple[ndarray]:
        """
        Locates a set of points inside the cells of the block.

        Parameters
        ----------
        x: Iterable or numpy.ndarray
            The coordinates of the points that we want to investigate.
        tol: float, Optional
            Floating point tolerance for detecting boundaries. Default is 1e-12.
        lazy: bool, Optional
            If False, the ckeck is performed for all cells in the block. If True,
            it is used in combination with parameter 'k' and the check is only performed
            for the k nearest neighbours of the input points. Default is True.
        k: int, Optional
            The number of neighbours for the case when 'lazy' is true. Default is 4.

        Returns
        -------
        numpy.ndarray
            The indices of 'x' that are inside a cell of the block.
        numpy.ndarray
            The block-local indices of the cells that include the points with
            the returned indices.
        numpy.ndarray
            The parametric coordinates of the located points inside the including cells.
        """
        NDIM: int = self.Geometry.number_of_spatial_dimensions
        if NDIM == 3:
            x = atleast2d(x, front=True)

            coords = self.source_coords()
            topo = self.topology()
            topo_tet = self.to_tetrahedra(flatten=True)
            ecoords_tet = points_of_cells(coords, topo_tet, centralize=False)
            tetmap = self.Geometry.tetmap()

            # perform point-in-polygon test for tetrahedra
            if lazy:
                centers_tet = cell_centers_bulk(coords, topo_tet)
                k_tet = min(k, len(centers_tet))
                neighbours_tet = k_nearest_neighbours(centers_tet, x, k=k_tet)
                nat_tet = _glob_to_nat_tet_bulk_knn_(
                    x, ecoords_tet, neighbours_tet
                )  # (nP, kTET, 4)
                pips_tet = _pip_tet_bulk_nat_(nat_tet, tol)  # (nP, kTET)
            else:
                nat_tet = _glob_to_nat_tet_bulk_(x, ecoords_tet)  # (nP, nTET, 4)
                pips_tet = _pip_tet_bulk_nat_(nat_tet, tol)  # (nP, nTET)

            # locate the points that are inside any of the cells
            pip = np.squeeze(np.any(pips_tet, axis=1))  # (nP)
            i_source = np.nonzero(np.atleast_1d(pip))  # (nP_)
            if lazy:
                points_to_tets, points_to_neighbours = _find_first_hits_knn_(
                    pips_tet[i_source], neighbours_tet[i_source]
                )
            else:
                points_to_tets, points_to_neighbours = _find_first_hits_(
                    pips_tet[i_source]
                )
            tets_to_cells = np.floor(np.arange(len(topo_tet)) / len(tetmap)).astype(int)
            i_target = tets_to_cells[points_to_tets]  # (nP_)

            # locate the cells that contain the points
            cell_tet_indices = np.tile(np.arange(tetmap.shape[0]), len(topo))[
                points_to_tets
            ]
            nat_tet = nat_tet[i_source]  # (nP_, nTET, 4)
            locations_target = _ntet_to_loc_bulk_(
                self.Geometry.master_coordinates(),
                nat_tet,
                tetmap,
                cell_tet_indices,
                points_to_neighbours,
            )

            return i_source, i_target, locations_target
        else:
            raise NotImplementedError

    def to_master(
        self,
        x: Union[Iterable, ndarray],
        frame: Optional[Union[ReferenceFrame, None]] = None,
        *,
        tol: float = 1e-8,
        max_iter: int = 20,
    ) -> Tuple[ndarray, ndarray]:
        """
        Returns the cells that contain some points, and the master coordinates of
        the points within them.

        The master coordinates are found with Newton's method on the isoparametric
        map of the cells, so curved and higher order cells are handled exactly. The
        master cell of each cell type is described in the docstring of its class.

        Parameters
        ----------
        x: Iterable or numpy.ndarray
            The coordinates of the points, of shape (nP, nD), or (nD,) for one point.
        frame: ReferenceFrame, Optional
            The frame of the coordinates. Default is None, which means the frame of
            the point cloud of the block.
        tol: float, Optional
            A point is in a cell if its master coordinates are in the master cell
            within `tol`, and its distance from the cell is at most `tol` times the
            diagonal of the bounding box of the cell. The latter matters for lines
            and surfaces in 3d, whose points must lie on them. Default is 1e-8.
        max_iter: int, Optional
            The maximum number of Newton iterations. Default is 20.

        Returns
        -------
        numpy.ndarray
            The block-local index of the cell that contains each point, of shape
            (nP,), and -1 for points outside the block. A point on the boundary of
            several cells gets the one with the smallest index.
        numpy.ndarray
            The master coordinates of the points, of shape (nP, nDM) where nDM is the
            number of dimensions of the cells, and NaN for points outside the block.

        Notes
        -----
        Lines and surfaces in 3d use the Gauss-Newton form of the iteration.

        References
        ----------
        .. [1] O. C. Zienkiewicz, R. L. Taylor and J. Z. Zhu, The Finite Element
           Method: Its Basis and Fundamentals, 7th ed., Butterworth-Heinemann, 2013.
        .. [2] J. Nocedal and S. J. Wright, Numerical Optimization, 2nd ed.,
           Springer, 2006, doi:10.1007/978-0-387-40065-5.

        Examples
        --------
        >>> import numpy as np
        >>> from sigmaepsilon.mesh import PolyData, PointData, grid
        >>> from sigmaepsilon.mesh.space import CartesianFrame
        >>> from sigmaepsilon.mesh.cells import H8
        >>> frame = CartesianFrame(dim=3)
        >>> coords, topo = grid(size=(2, 1, 1), shape=(2, 1, 1), eshape="H8")
        >>> mesh = PolyData(
        ...     PointData(x=coords, frame=frame),
        ...     H8(topology=topo, frames=frame),
        ... )
        >>> x = np.array([[0.25, 0.25, 0.25], [1.5, 0.5, 0.5], [3.0, 0.0, 0.0]])
        >>> cells, xm = mesh.celldata.to_master(x)
        >>> cells.tolist()
        [0, 1, -1]
        >>> np.round(xm, 8).tolist()
        [[-0.5, -0.5, -0.5], [0.0, 0.0, 0.0], [nan, nan, nan]]
        """
        x = np.array(x, dtype=float)
        x = x.reshape(1, -1) if x.ndim == 1 else x
        if frame is not None:
            x = PointCloud(x, frame=frame).show(self._frame_of_points_())
        coords = self.source_coords()
        if x.ndim != 2 or x.shape[1] != coords.shape[1]:
            raise ValueError(
                f"The points need {coords.shape[1]} coordinates, like the points of "
                f"the block, got an array of shape {x.shape}"
            )

        G = self.Geometry
        nDM = G.number_of_spatial_dimensions
        lcoords = G.master_coordinates()
        if nDM == 1:
            shp = lambda xi: G.shape_function_values(xi[:, 0])
            dshp = lambda xi: G.shape_function_derivatives(xi[:, 0])
        else:
            shp, dshp = G.shape_function_values, G.shape_function_derivatives

        nP = len(x)
        cells = np.full(nP, -1, dtype=int)
        xm = np.full((nP, nDM), np.nan)
        topo = self.topology().to_numpy()
        if nP == 0 or len(topo) == 0:
            return cells, xm
        ecoords = coords[topo]

        # the nodes of quadratic cells don't bound their curved edges
        pad = tol if G.number_of_nodes <= 2**nDM else 0.25
        i_points, i_cells = candidate_pairs(x, ecoords, pad)
        if len(i_points) == 0:
            return cells, xm
        xi0 = np.tile(np.atleast_1d(G.master_center()), (len(i_points), 1))
        xi, dist = newton_to_master(
            x[i_points], ecoords[i_cells], xi0, shp, dshp, max_iter=max_iter
        )
        ec = ecoords[i_cells]
        size = np.linalg.norm(ec.max(axis=1) - ec.min(axis=1), axis=1)
        A, b = master_domain(lcoords)
        ok = (dist <= tol * size) & inside_master(
            np.nan_to_num(xi, nan=np.inf), A, b, tol
        )

        # pairs are sorted by point, then cell: the first hit has the smallest index
        i_points, i_cells, xi = i_points[ok], i_cells[ok], xi[ok]
        found, first = np.unique(i_points, return_index=True)
        cells[found] = i_cells[first]
        xm[found] = xi[first]
        return cells, xm

    def _frame_of_points_(self) -> ReferenceFrame:
        # the cells of a mesh always have their point data
        return self.pointdata.frame

    def centers(self, target: Optional[Union[CartesianFrame, None]] = None) -> ndarray:
        """
        Returns the centers of the cells of the block as a 1d float
        NumPy array.

        Parameters
        ----------
        target: CartesianFrame, Optional
            A target frame. If provided, coordinates are returned in
            this frame, otherwise they are returned in the global frame.
            Default is None.
        """
        coords = self.source_coords()
        t = self.topology().to_numpy()
        centers = cell_centers_bulk(coords, t)
        if target:
            pc = PointCloud(centers, frame=self.source_frame())
            centers = pc.show(target)
        return centers

    def normals(self) -> ndarray:
        """
        Returns the normals of the cells as a 2d NumPy array.
        """
        if self.Geometry.number_of_spatial_dimensions == 2:
            return ascont(self._frame_storage_().axis(2))
        else:
            raise NotImplementedError("This is only available for 2d cells.")

    def unique_indices(self) -> ndarray:
        """
        Returns the indices of the points involved in the cells of the block
        as a 1d integer NumPy array.
        """
        return np.unique(self.topology())

    def points_involved(self) -> PointCloud:
        """
        Returns the points involved in the cells of the block.
        """
        return self.source_points()[self.unique_indices()]

    def detach_points_cells(self) -> Tuple[ndarray]:
        """
        Returns the detached coordinate and topology array of the block.
        """
        coords = self.container.source().coords()
        topo = self.topology().to_numpy()
        return detach_mesh_bulk(coords, topo)

    def to_vtk(self, detach: bool = False) -> Any:
        """
        Returns the block as a VTK object.

        Parameters
        ----------
        detach: bool, Optional
            Wether to detach the mesh or not. Default is False.
        """
        coords = self.container.source().coords()
        topo = self.topology().to_numpy()
        topo = topology_to_vtk(self.Geometry, topo)
        vtkid: int = self.Geometry.vtk_cell_id
        if detach:
            ugrid = mesh_to_vtk(*detach_mesh_bulk(coords, topo), vtkid)
        else:
            ugrid = mesh_to_vtk(coords, topo, vtkid)
        return ugrid

    if __haspyvista__:

        def to_pv(
            self, detach: bool = False
        ) -> Union[pv.UnstructuredGrid, pv.PolyData]:
            """
            Returns the block as a PyVista object.

            Parameters
            ----------
            detach: bool, Optional
                Wether to detach the mesh or not. Default is False.
            """
            return pv.wrap(self.to_vtk(detach=detach))

    def extract_surface(self, detach: bool = False) -> Tuple[ndarray]:
        """
        Extracts the surface of the object as a 2-tuple of NumPy arrays
        representing the coordinates and the topology of a triangulation.

        Parameters
        ----------
        detach: bool, Optional
            Wether to detach the mesh or not. Default is False.
        """

        if self.Geometry.number_of_spatial_dimensions == 3:
            grid = self.to_pv(detach=False)
            if "algorithm" in signature(grid.extract_surface).parameters:
                # newer versions of PyVista warn that the default changes
                pvs = grid.extract_surface(algorithm="dataset_surface")
            else:  # pragma: no cover
                pvs = grid.extract_surface()
            s = pvs.triangulate().cast_to_unstructured_grid()
            topo = s.cells_dict[5]
            if detach:
                return s.points, topo
            else:
                # the points of the grid are in the ambient frame, like in `to_vtk`
                ambient = self.container.source().coords()
                imap = index_of_closest_point(ambient, np.array(s.points, dtype=float))
                topo = rewire(topo, imap)
                return self.source_coords(), topo
        else:
            raise NotImplementedError

    def boundary(self, detach: bool = False) -> Tuple[ndarray]:
        """
        Alias for :func:`extract_surface`.
        """
        if self.Geometry.number_of_spatial_dimensions == 3:
            return self.extract_surface(detach=detach)
        else:
            raise NotImplementedError

    def _rotate_(self, *args, **kwargs):
        """
        Deprecated and removed in 4.0, like :meth:`PolyData.rotate`. Turns the frames
        of the cells.
        """
        warn_change(
            f"`{type(self).__name__}._rotate_` is deprecated; it is removed in 4.0, "
            "like `PolyData.rotate`, since the frames of the cells are fixed after "
            "construction",
            DeprecationWarning,
            stacklevel=caller_stacklevel(),
        )
        self._rotate_frames_(*args, **kwargs)

    def _rotate_frames_(self, *args, **kwargs):
        # called by the rotations of the hosting mesh, turns every stored frame once
        if self.has_frames:
            storage = self._frames_
            axes = storage.axes
            source_frame = self.container.source().frame
            new_axes = (
                CartesianFrame(
                    axes if axes.ndim == 3 else axes[None], assume_cartesian=True
                )
                .rotate(*args, **kwargs)
                .show(source_frame)
            )
            if axes.ndim == 2:
                new_axes = new_axes[0]
            self._frames_ = FrameStorage(new_axes, len(self), index=storage.index)


_frames_getter = CellData.frames.fget


class CellData1d(CellData[PolyDataT, PointDataT]):
    """
    Base class of 1d cell types. The volume of a cell is its length times the cross
    sectional area `A`.
    """

    class Schema:
        A = FieldSpec(kind="scalar", location="cell", dtype="float64")

    _geometry_dimension_ = 1


class CellData2d(CellData[PolyDataT, PointDataT]):
    """
    Base class of 2d cell types. The volume of a cell is its area times the thickness
    `t`.
    """

    class Schema:
        t = FieldSpec(kind="scalar", location="cell", dtype="float64")

    _geometry_dimension_ = 2


class CellData3d(CellData[PolyDataT, PointDataT]):
    """
    Base class of 3d cell types.
    """

    _geometry_dimension_ = 3
