from copy import copy, deepcopy
import copyreg
from typing import (
    Iterator,
    Union,
    Hashable,
    Iterable,
    Tuple,
    Any,
    ClassVar,
    Generic,
    Optional,
    Callable,
    Generator,
    Literal,
)
from types import NoneType
from collections import defaultdict
from collections.abc import Mapping
import warnings
import importlib
import os
from difflib import get_close_matches

from numpy import ndarray
import numpy as np
from scipy.sparse import spmatrix, csr_matrix as csr_scipy, diags as scipy_diags
import awkward as ak
from meshio import Mesh as MeshioMesh

from sigmaepsilon.deepdict import DeepDict, Key
from sigmaepsilon.core.warning import SigmaEpsilonPerformanceWarning
from sigmaepsilon.math.linalg.sparse import csr_matrix, JaggedArray
from sigmaepsilon.math.linalg import Vector, ReferenceFrame as FrameLike
from sigmaepsilon.math import atleast1d, minmax

from ..typing import (
    PolyDataProtocol as PDP,
    CellDataProtocol,
    PolyDataT,
    PointDataT,
    CellDataT,
)

from .._deprecation import (
    DeprecatedClassAttribute,
    caller_stacklevel,
    renamed_keyword,
    warn_change,
    warn_deprecated,
)
from ._state import deepcopy_from_state
from .blockconfig import Attrs, BlockConfig, Style
from .cascade import cascade, jagged_rows
from .pointdata import PointData
from .registry import containers
from .celldata import CellData
from ..space import CartesianFrame, PointCloud
from ..indexmanager import IndexManager
from ..topoarray import TopologyArray

from ..utils.topology.topo import inds_to_invmap_as_dict, remap_topo_1d
from ..utils.utils import (
    cells_coords,
    cells_around,
    cell_centers_bulk,
    explode_mesh_data_bulk,
    nodal_distribution_factors,
)
from ..utils.knn import k_nearest_neighbours as KNN
from ..cells import T3 as Triangle
from ..utils.space import (
    index_of_closest_point,
    index_of_furthest_point,
    frames_of_surfaces,
)
from ..utils.topology import (
    nodal_adjacency,
    detach_mesh_data_bulk,
    detach_mesh_bulk,
    cells_at_nodes,
)
from ..helpers import importers, exporters, plotters
from ..config import __hasvtk__, __haspyvista__, __hasmatplotlib__

VectorLike = Union[Vector, ndarray]

__all__ = ["PolyData"]


def _fill_value(cls: type, field: str, defaults: defaultdict) -> Any:
    """
    The value of a field for the blocks that don't have it, when the blocks of a mesh
    are merged: the default given for it, True for flags such as the activity (a
    block without activity is active), and NaN otherwise.
    """
    if field in defaults:
        return defaults[field]
    target = cls._export_target(field)
    if target[0] == "core":
        if np.dtype(cls.Schema.spec(target[1]).dtype).kind == "b":
            return True
    return np.nan


def _nones(n: int) -> ak.Array:
    """An Awkward array of `n` None values, of unknown type."""
    index = ak.index.Index64(np.full(n, -1, dtype=np.int64))
    return ak.Array(ak.contents.IndexedOptionArray(index, ak.contents.EmptyArray()))


def _concatenate(arrays: list[ak.Array]) -> ak.Array:
    """
    Concatenates the exports of the blocks. A field that a block doesn't have is
    None for its items, so the field has an option type.
    """
    if not arrays:
        return ak.Array([])
    if len(arrays) == 1:
        return arrays[0]
    names = list(dict.fromkeys(f for a in arrays for f in a.fields))
    filled = []
    for array in arrays:
        for name in names:
            if name not in array.fields:
                array = ak.with_field(array, _nones(len(array)), name)
        filled.append(array[names])
    return ak.concatenate(filled)


def _warn_rotation(name: str) -> None:
    warn_change(
        f"`PolyData.{name}` is deprecated; it is removed in 4.0. It turns the points "
        "and the frames of the cells, but no data given in them. Rotate the coordinates "
        "before building the mesh, for example with `PointCloud(x).rotate(...)`",
        DeprecationWarning,
        stacklevel=caller_stacklevel(),
    )


# the representations of PyVista, which used to be set with the keyword `style`
_PYVISTA_REPRESENTATIONS = ("surface", "wireframe", "points", "points_gaussian")


class PolyData(DeepDict[Hashable, PDP | Any], Generic[PointDataT, CellDataT]):
    """
    A class to handle complex polygonal meshes.

    The `PolyData` class is the most important class in the library
    and a backbone of all mesh classes.

    The implementation is based on the `Awkward` library, which provides
    memory-efficient, numba-jittable data classes to deal with dense, sparse,
    complete or incomplete data. These data structures are managed in pure
    Python by the `DeepDict` class.

    The class accepts several kinds of inputs, allowing for a wide range of
    possible use cases. The fastes way to create a PolyData is from predefined
    `PointData` and `CellData` instances, defined separately.

    Parameters
    ----------
    pointdata: Union[PointData, CellData], Optional
        A PointData or a CellData instance. Default is None.
    celldata: Union[CellData, PointData], Optional
        A CellData instance, or a PointData instance if the first argument is a
        CellData. Default is None.
    pd, cd: Optional
        Deprecated, use `pointdata` and `celldata`.

    Examples
    --------
    To create a simple cube:

    >>> from sigmaepsilon.mesh import PolyData, PointData
    >>> from sigmaepsilon.mesh.grid import grid
    >>> from sigmaepsilon.mesh.space import StandardFrame
    >>> from sigmaepsilon.mesh.cells import H27
    >>> size = Lx, Ly, Lz = 100, 100, 100
    >>> shape = nx, ny, nz = 10, 10, 10
    >>> coords, topo = grid(size=size, shape=shape, eshape='H27')
    >>> frame = StandardFrame(dim=3)
    >>> mesh = PolyData(pointdata=PointData(x=coords, frame=frame))
    >>> mesh['A', 'Part1'] = PolyData(celldata=H27(topology=topo[:10], frames=frame))
    >>> mesh['A', 'Part2'] = PolyData(celldata=H27(topology=topo[10:-10], frames=frame))
    >>> mesh['A', 'Part3'] = PolyData(celldata=H27(topology=topo[-10:], frames=frame))
    >>> mesh.plot()  # doctest: +SKIP

    Load a mesh from a PyVista object:

    >>> from pyvista import examples
    >>> from sigmaepsilon.mesh import PolyData
    >>> bunny = examples.download_bunny_coarse()
    >>> mesh = PolyData.from_pv(bunny)

    Read from a .vtk file:

    >>> from sigmaepsilon.mesh import PolyData
    >>> from sigmaepsilon.mesh.downloads import download_stand
    >>> vtkpath = download_stand()
    >>> mesh = PolyData.read(vtkpath)

    See also
    --------
    :class:`~sigmaepsilon.mesh.data.trimesh.TriMesh`
    :class:`~sigmaepsilon.mesh.data.pointdata.PointData`
    :class:`~sigmaepsilon.mesh.data.celldata.CellData`
    """

    label: ClassVar[str | None] = "PolyData"
    base_label: ClassVar[str | None] = None

    pointdata_class: ClassVar[type[PointData]] = PointData
    # the model of `config` from 4.0 on
    config_class: ClassVar[type[BlockConfig]] = BlockConfig
    # set by subclasses that use the deprecated `_point_array_class_`
    _pointcloud_class_: ClassVar[type[PointCloud] | None] = None

    _point_class_ = DeprecatedClassAttribute("pointdata_class")
    _point_array_class_ = DeprecatedClassAttribute("pointdata_class.pointcloud_class")
    _frame_class_ = CartesianFrame

    def __init_subclass__(cls, **kwargs) -> NoneType:
        super().__init_subclass__(**kwargs)
        for old, new in (
            ("_point_class_", "pointdata_class"),
            ("_point_array_class_", "_pointcloud_class_"),
        ):
            if old in cls.__dict__:
                warn_deprecated(
                    f"{cls.__name__}.{old}",
                    PolyData.__dict__[old].new,
                )
                setattr(cls, new, cls.__dict__[old])
                delattr(cls, old)
        if not (
            isinstance(cls.config_class, type)
            and issubclass(cls.config_class, BlockConfig)
        ):
            raise TypeError(
                f"{cls.__name__}.config_class must be a subclass of BlockConfig"
            )
        containers.register(cls)

    def __init__(
        self,
        pointdata: Optional[Union[PointData, CellData, NoneType]] = None,
        celldata: Optional[Union[CellData, PointData, NoneType]] = None,
        *args,
        pd: Optional[Union[PointData, CellData, NoneType]] = None,
        cd: Optional[Union[CellData, PointData, NoneType]] = None,
        **kwargs,
    ):
        pointdata = renamed_keyword(self, "pd", pd, "pointdata", pointdata)
        celldata = renamed_keyword(self, "cd", cd, "celldata", celldata)

        self._reset_point_data()
        self._reset_cell_data()
        self._parent = None
        # `DeepDict.__init__` comes later, but the ids can be read before it,
        # e.g. by `isinstance` against a protocol on Python 3.10
        self._locked = None
        self._config = self.config_class()
        self._cid2bid = None  # maps cell indices to block indices
        self._bid2b = None  # maps block indices to block addresses
        self._pointdata = None
        self._celldata = None

        self._cache_ = {}  # results computed while the mesh is locked

        for data in (pointdata, celldata):
            if isinstance(data, PointData):
                self.pointdata = data
            elif isinstance(data, CellData):
                self.celldata = data

        if self.celldata is not None:
            self.celldata.pointdata = self.pointdata

        for key, value in dict(*args, **kwargs).items():
            _check_block(key, value)
        super().__init__(*args, **kwargs)

        if self.celldata is not None:
            self.celltype = self.celldata.__class__
            self.celldata.container = self

    def __getstate__(self) -> dict:
        # The parent, the key and the mappers are left out, they are restored or
        # generated again by the parent and by `lock`.
        attributes = self.__dict__.copy()
        attributes["_cid2bid"] = None
        attributes["_bid2b"] = None
        attributes["_cache_"] = {}

        return {
            "attributes": attributes,
            "name": self._name,
            "items": list(self.items()),
        }

    def __setstate__(self, state: dict) -> None:
        self._parent = None
        self._key = None
        self._locked = None
        self._name = state["name"]
        self.__dict__.update(state["attributes"])
        if not isinstance(self.__dict__.get("_config"), BlockConfig):
            # the configuration of 3.x, a `DeepDict`, has no counterpart in 4.0
            self._config = self.config_class()
        # index managers of 3.7, the ids are computed since 3.8
        self.__dict__.pop("_point_index_manager", None)
        self.__dict__.pop("_cell_index_manager", None)
        self._cache_ = {}

        if self.pointdata is not None:
            self.pointdata.container = self

        if self.celldata is not None:
            self.celldata.container = self

        # The items are set without the hooks of `DeepDict`, because those would
        # generate new indices. Items of 3.x that are not blocks are left out.
        dropped = [
            key for key, value in state["items"] if not isinstance(value, PolyData)
        ]
        if dropped:
            warnings.warn(
                f"The items {dropped} of a pickled PolyData are not blocks and are "
                "left out: from 4.0 on the items of a PolyData are blocks only. Keep "
                "other data in `block.config.attrs` or `block.config.meta`",
                UserWarning,
                stacklevel=2,
            )
        for key, value in state["items"]:
            if key in dropped:
                continue
            dict.__setitem__(self, key, value)
            if isinstance(value, DeepDict):
                value._parent = self
                value._key = key

    def __reduce__(self) -> tuple:
        # The items are part of the state. The implementation of `DeepDict` returns
        # the items only, without the attributes that hold the data.
        return copyreg.__newobj__, (type(self),), self.__getstate__()

    def __deepcopy__(self: PolyDataT, memo: dict) -> PolyDataT:
        return deepcopy_from_state(self, memo)

    def __copy__(self: PolyDataT) -> PolyDataT:
        result = type(self)()
        result.config = self.config.model_copy(deep=True)

        # self
        if self.pointdata is not None:
            result.pointdata = self.pointdata

        if self.celldata is not None:
            result.celldata = self.celldata

        for k, v in self.__dict__.items():
            if k not in result.__dict__:
                setattr(result, k, v)

        # children
        l0 = len(self.address)
        for b in self.blocks(inclusive=False, deep=True):
            addr = b.address

            if len(addr) > l0:
                # mesh object
                b_result = PolyData(b.pointdata, b.celldata)
                b_result.config = b.config.model_copy(deep=True)
                result[addr[l0:]] = b_result

                for k, v in b.__dict__.items():
                    if k not in b_result.__dict__:
                        setattr(b_result, k, v)

        return result

    def copy(self: PolyDataT) -> PolyDataT:
        """
        Returns a shallow copy.
        """
        return copy(self)

    def deepcopy(self: PolyDataT) -> PolyDataT:
        """
        Returns a deep copy.

        The copy has everything the original has, including the configuration, the
        types of the blocks and the global indices, but it is not locked. If the
        object is part of a mesh, the copy is the root of a new mesh, with its own
        global indices.
        """
        return deepcopy(self)

    def __getitem__(self: PolyDataT, key) -> PolyDataT:
        """
        Returns the block of a key, or of a tuple of keys for a nested block.

        A missing key raises a :class:`KeyError` that names close matches. Nested
        blocks are created in one step with a tuple key.

        .. versionchanged:: 4.0.0
            A missing key raises a :class:`KeyError` instead of creating a block.

        Examples
        --------
        >>> from sigmaepsilon.mesh import PolyData
        >>> mesh = PolyData()
        >>> mesh["Solids", "Part1"] = PolyData()
        >>> mesh["Solids"].address
        ['Solids']
        >>> mesh["Solds"]  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        ...
        KeyError: "No block 'Solds' in the root (did you mean 'Solids'?)..."
        """
        if not isinstance(key, (list, tuple)):
            plain = key.wrapped if isinstance(key, Key) else key
            if isinstance(plain, Hashable) and not dict.__contains__(self, plain):
                raise KeyError(_missing_block_message(self, plain))
        return super().__getitem__(key)

    def __setitem__(self, key, value) -> NoneType:
        """
        Sets a block, or a nested block with a tuple of keys, creating the blocks
        between.

        .. versionchanged:: 4.0.0
            The items are blocks only, anything else raises a :class:`TypeError`.
        """
        if not isinstance(key, (list, tuple)):
            _check_block(key.wrapped if isinstance(key, Key) else key, value)
        super().__setitem__(key, value)

    @property
    def pointdata(self) -> PointDataT:
        """
        Returns the attached pointdata.
        """
        return self._pointdata

    @pointdata.setter
    def pointdata(self, pd: PointData | NoneType) -> NoneType:
        """
        Returns the attached pointdata.
        """
        if pd is not None and not isinstance(pd, PointData):
            raise TypeError("Value must be a PointData instance.")
        self._pointdata = pd
        if isinstance(pd, PointData):
            self._pointdata.container = self
        self._clear_cache_()

    @property
    def pd(self) -> PointDataT:
        """
        Deprecated, use :attr:`pointdata`.
        """
        warn_deprecated("PolyData.pd", "PolyData.pointdata")
        return self.pointdata

    @property
    def celldata(self) -> CellDataT:
        """
        Returns the attached celldata.
        """
        return self._celldata

    @celldata.setter
    def celldata(self, cd: CellData | NoneType) -> NoneType:
        """
        Returns the attached celldata.
        """
        if cd is not None and not isinstance(cd, CellData):
            raise TypeError("Value must be a CellData instance.")
        self._celldata = cd
        if isinstance(cd, CellData):
            self._celldata.container = self
        self._clear_cache_()

    @property
    def cd(self) -> CellDataT:
        """
        Deprecated, use :attr:`celldata`.
        """
        warn_deprecated("PolyData.cd", "PolyData.celldata")
        return self.celldata

    def lock(self: PolyDataT, create_mappers: bool = False) -> PolyDataT:
        """
        Locks the layout. If a `PolyData` instance is locked,
        missing keys are handled the same way as they would've been handled
        if it was a `dict`. Also, setting or deleting items in a locked
        dictionary and not possible and you will experience an error upon
        trying.

        The object is returned for continuation.

        Parameters
        ----------
        create_mappers: bool, Optional
            If True, some mappers are generated to speed up certain types of
            searches, like finding a block containing cells based on their
            indices.
        """
        self._cache_ = {}
        if create_mappers and self._cid2bid is None:
            bid2b, cid2bid = self._create_mappers_()
            self._cid2bid = cid2bid  # maps cell indices to block indices
            self._bid2b = bid2b  # maps block indices to block addresses
        super().lock()
        return self

    def unlock(self: PolyDataT) -> PolyDataT:
        """
        Releases the layout. If a `sigmaepsilon.mesh` instance is not locked,
        a missing key creates a new level in the layout, also setting and
        deleting items becomes an option. Additionally, mappers created with
        the call `generate_cell_mappers` are deleted.

        The object is returned for continuation.
        """
        self._locked = False
        self._cid2bid = None  # maps cell indices to block indices
        self._bid2b = None  # maps block indices to block addresses
        self._cache_ = {}
        super().unlock()
        return self

    def blocks_of_cells(self, i: int | Iterable | NoneType = None) -> dict:
        """
        Returns a dictionary that maps cell indices to blocks.
        """
        assert self.is_root(), "This must be called on the root object."

        if self._cid2bid is None:
            warnings.warn(
                "Calling 'obj.lock(create_mappers=True)' creates additional"
                " mappers that make lookups like this much more efficient. "
                "See the doc of the sigmaepsilon.mesh library for more details.",
                SigmaEpsilonPerformanceWarning,
            )
            bid2b, cid2bid = self._create_mappers_()
        else:
            cid2bid = self._cid2bid
            bid2b = self._bid2b

        if i is None:
            return {cid: bid2b[bid] for cid, bid in cid2bid.items()}

        cids = atleast1d(i)
        bids = [cid2bid[cid] for cid in cids]
        cid2b = {cid: bid2b[bid] for cid, bid in zip(cids, bids)}

        return cid2b

    def _create_mappers_(self) -> Tuple[dict, dict]:
        """
        Generates mappers between cells and blocks to speed up some
        queries. This can only be called on the root object.
        The object is returned for continuation.
        """
        assert self.is_root(), "This must be called on the root object."
        bid2b = {}  # block index to block address
        cids = []  # cell indices
        bids = []  # block infices of cells
        for bid, b in enumerate(self.cellblocks(inclusive=True)):
            bid2b[bid] = b
            cids.append(b.celldata.id)
            bids.append(np.full(len(b.celldata), bid))
        cids = np.concatenate(cids)
        bids = np.concatenate(bids)
        cid2bid = {cid: bid for cid, bid in zip(cids, bids)}
        return bid2b, cid2bid

    def to_dict(self) -> dict[str, Any]:
        """
        Returns the format-neutral description of the mesh, or of the subtree of this
        block, and the arrays it refers to: a dict with the keys ``"description"``
        (JSON values only) and ``"arrays"`` (NumPy arrays by name). The file formats
        are built on it, and :meth:`from_dict` builds the mesh again.

        See :mod:`sigmaepsilon.mesh.io.description` for what is saved.

        .. versionadded:: 4.0.0

        Examples
        --------
        >>> from sigmaepsilon.mesh import PolyData, PointData, CartesianFrame, grid
        >>> from sigmaepsilon.mesh.cells import H8
        >>> coords, topology = grid(size=(1, 1, 1), shape=(2, 2, 2), eshape="H8")
        >>> frame = CartesianFrame(dim=3)
        >>> mesh = PolyData(pointdata=PointData(x=coords, frame=frame))
        >>> mesh["Solids"] = PolyData(celldata=H8(topology=topology, frames=frame))
        >>> mesh["Solids"].config.attrs.material = "steel"
        >>> d = mesh.to_dict()
        >>> sorted(d)
        ['arrays', 'description']
        >>> PolyData.from_dict(d)["Solids"].config.attrs.material
        'steel'
        """
        from ..io.description import to_dict

        return to_dict(self)

    @classmethod
    def from_dict(
        cls: type[PolyDataT],
        d: Mapping[str, Any],
        *,
        resolve: Literal["saved", "base"] = "saved",
        migrate: bool = True,
        on_newer: Literal["opaque", "error"] = "opaque",
        on_missing: Literal["opaque", "error"] = "opaque",
    ) -> PolyDataT:
        """
        Builds a mesh from the output of :meth:`to_dict`.

        The mesh comes back as the classes it was saved with, as long as the class of
        the root is this class or a subclass of it.

        .. versionadded:: 4.0.0

        Parameters
        ----------
        d: Mapping
            A dict with the keys ``"description"`` and ``"arrays"``.
        resolve: str, Optional
            ``"saved"`` for the classes the mesh was saved with, read through the
            entry points of other packages if necessary. ``"base"`` for the nearest
            classes of `sigmaepsilon.mesh` only, without reading any entry point.
            Default is ``"saved"``.
        migrate: bool, Optional
            If False, fields saved with an older schema version of their package
            raise instead of being migrated. Default is True.
        on_newer: str, Optional
            ``"opaque"`` keeps the fields of a package that are newer than the
            installed version as they are, with a warning, and saves them again
            unchanged; ``"error"`` raises. Default is ``"opaque"``.
        on_missing: str, Optional
            The same for the fields of a package that isn't installed. Default is
            ``"opaque"``.

        Raises
        ------
        TypeError
            If the saved class of the root isn't this class or a subclass of it.
        ValueError
            If `d` isn't the description of a mesh, or the fields of a package can't
            be loaded (see :mod:`~sigmaepsilon.mesh.io.migrations`).

        Examples
        --------
        >>> import numpy as np
        >>> from sigmaepsilon.mesh import PolyData, LineData, PointData
        >>> from sigmaepsilon.mesh.cells import L2
        >>> points = PointData(x=np.eye(3))
        >>> mesh = LineData(points, L2(topology=np.array([[0, 1], [1, 2]])))
        >>> type(PolyData.from_dict(mesh.to_dict())).__name__
        'LineData'
        """
        from ..io.description import from_dict

        return from_dict(
            d,
            cls,
            resolve=resolve,
            migrate=migrate,
            on_newer=on_newer,
            on_missing=on_missing,
        )

    def save(self, path: str | os.PathLike, **options) -> NoneType:
        """
        Saves the mesh, or the subtree of this block, to a file. The suffix of the
        file name chooses the format, there is no default:

        - ``.npz``: a NumPy archive, needs nothing beyond NumPy. Options:
          ``compress`` (default False).
        - ``.h5`` or ``.hdf5``: HDF5, needs `h5py` (``pip install
          sigmaepsilon.mesh[hdf5]``). Options: ``compression`` (default
          ``"gzip"``) and ``compression_opts``.

        Every format saves everything :meth:`to_dict` describes, so :meth:`load`
        gives back the same mesh.

        .. versionadded:: 4.0.0

        Raises
        ------
        ValueError
            If the file name has no suffix, or a suffix that names no format.
        ImportError
            If the format needs a package that isn't installed.

        Examples
        --------
        >>> import os, tempfile
        >>> import numpy as np
        >>> from sigmaepsilon.mesh import PolyData, PointData
        >>> from sigmaepsilon.mesh.cells import T3
        >>> mesh = PolyData(PointData(x=np.eye(3)), T3(topology=np.array([[0, 1, 2]])))
        >>> path = os.path.join(tempfile.mkdtemp(), "model.npz")
        >>> mesh.save(path)
        >>> type(PolyData.load(path).celldata).__name__
        'T3'
        >>> mesh.save("model")
        Traceback (most recent call last):
        ...
        ValueError: The file name 'model' has no suffix, so it names no format; use one of .h5, .hdf5, .npz
        """
        from ..io.backends import save

        save(self, path, **options)

    @classmethod
    def load(
        cls: type[PolyDataT],
        path: str | os.PathLike,
        *,
        resolve: Literal["saved", "base"] = "saved",
        migrate: bool = True,
        on_newer: Literal["opaque", "error"] = "opaque",
        on_missing: Literal["opaque", "error"] = "opaque",
    ) -> PolyDataT:
        """
        Loads a mesh from a file saved with :meth:`save`, in the format named by the
        suffix of the file name.

        The mesh comes back as the classes it was saved with, as long as the class of
        the root is this class or a subclass of it, see :meth:`from_dict`.

        .. versionadded:: 4.0.0

        Parameters
        ----------
        path: str or os.PathLike
            The file.
        resolve: str, Optional
            ``"saved"`` for the classes the mesh was saved with, ``"base"`` for the
            nearest classes of `sigmaepsilon.mesh` only, see :meth:`from_dict`.
            Default is ``"saved"``.
        migrate: bool, Optional
            If False, fields saved with an older schema version of their package
            raise instead of being migrated. Default is True.
        on_newer: str, Optional
            ``"opaque"`` keeps the fields of a package that are newer than the
            installed version as they are, with a warning, and saves them again
            unchanged; ``"error"`` raises. Default is ``"opaque"``.
        on_missing: str, Optional
            The same for the fields of a package that isn't installed. Default is
            ``"opaque"``.

        Raises
        ------
        ValueError
            If the file isn't a `sigmaepsilon.mesh` file, its name names no format,
            or the fields of a package can't be loaded (see
            :mod:`~sigmaepsilon.mesh.io.migrations`).
        TypeError
            If the saved class of the root isn't this class or a subclass of it.
        """
        from ..io.backends import load

        return load(
            path,
            cls,
            resolve=resolve,
            migrate=migrate,
            on_newer=on_newer,
            on_missing=on_missing,
        )

    @classmethod
    def read(
        cls: PolyDataT,
        *args,
        celltypes: Optional[dict[int, type]] = None,
        **kwargs,
    ) -> PolyDataT:
        """
        Reads from a file using PyVista. The arguments are passed on to
        :func:`pyvista.read`, except `celltypes`, which is the same as for
        :func:`from_pv`.

        Example
        -------
        Download a .vtk file and read it:

        >>> from sigmaepsilon.mesh import PolyData
        >>> from sigmaepsilon.mesh.downloads import download_stand
        >>> vtkpath = download_stand(read=False)
        >>> mesh = PolyData.read(vtkpath)
        """
        if not __haspyvista__:
            raise ImportError("PyVista is not available.")
        pv = importlib.import_module("pyvista")
        return cls.from_pv(pv.read(*args, **kwargs), celltypes=celltypes)

    @classmethod
    def from_meshio(
        cls: PolyDataT,
        mesh: MeshioMesh,
        celltypes: Optional[dict[str, type]] = None,
    ) -> PolyDataT:
        """
        Returns a :class:`~sigmaepsilon.mesh.polydata.PolyData` instance from
        a :class:`meshio.Mesh` instance. The classes of the cells can be given
        by the type names of meshio in `celltypes`, for example
        ``{"triangle": MyT3}``, the others are the cell types of `sigmaepsilon.mesh`.

        .. note::
            See https://github.com/nschloe/meshio for formats supported by
            ``meshio``. Be sure to install ``meshio`` with ``pip install
            meshio`` if you wish to use it.
        """
        importer: Callable = importers["meshio"]
        return importer(mesh, celltypes)

    @classmethod
    def from_pv(
        cls: PolyDataT, pvobj, celltypes: Optional[dict[int, type]] = None
    ) -> PolyDataT:
        """
        Returns a :class:`~sigmaepsilon.mesh.polydata.PolyData` instance from
        a :class:`pyvista.PolyData` or a :class:`pyvista.UnstructuredGrid`
        instance. The classes of the cells can be given by VTK cell type id in
        `celltypes`, for example ``{5: MyT3}``, the others are the cell types of
        `sigmaepsilon.mesh`.

        .. note::
            See https://github.com/pyvista/pyvista for more examples with
            ``pyvista``. Be sure to install ``pyvista`` with ``pip install
            pyvista`` if you wish to use it.

        Example
        -------
        >>> from pyvista import examples
        >>> from sigmaepsilon.mesh import PolyData
        >>> bunny = examples.download_bunny_coarse()
        >>> mesh = PolyData.from_pv(bunny)
        """
        importer: Callable = importers["PyVista"]
        return importer(pvobj, celltypes)

    def to_dataframe(
        self,
        *args,
        point_fields: Optional[Union[Iterable[str], None]] = None,
        cell_fields: Optional[Union[Iterable[str], None]] = None,
        **kwargs,
    ) -> Any:
        """
        Returns the data contained within the mesh to pandas dataframes.

        Parameters
        ----------
        point_fields: Iterable[str], Optional
            A list of keys that might identify data in a database for the
            points in the mesh. Default is None.
        cell_fields: Iterable[str], Optional
            A list of keys that might identify data in a database for the
            cells in the mesh. Default is None.

        Example
        -------
        >>> from sigmaepsilon.mesh.downloads import download_stand
        >>> mesh = download_stand(read=True)
        >>> _ = mesh.to_dataframe(point_fields=mesh.pointdata.fields)
        """
        ak_pd, ak_cd = self.to_ak(
            *args, point_fields=point_fields, cell_fields=cell_fields
        )
        return ak.to_dataframe(ak_pd, **kwargs), ak.to_dataframe(ak_cd, **kwargs)

    def to_parquet(
        self,
        path_pd: str,
        path_cd: str,
        *args,
        point_fields: Optional[Union[Iterable[str], None]] = None,
        cell_fields: Optional[Union[Iterable[str], None]] = None,
        **kwargs,
    ) -> None:
        """
        Saves the data contained within the mesh to parquet files.

        Parameters
        ----------
        path_pd: str
            File path for point-related data.
        path_cd: str
            File path for cell-related data.
        point_fields: Iterable[str], Optional
            A list of keys that might identify data in a database for the
            points in the mesh. Default is None.
        cell_fields: Iterable[str], Optional
            A list of keys that might identify data in a database for the
            cells in the mesh. Default is None.

        Example
        -------
        >>> from sigmaepsilon.mesh.downloads import download_stand
        >>> mesh = download_stand(read=True)
        >>> _ = mesh.to_parquet('pd.parquet', 'cd.parquet', point_fields=mesh.pointdata.fields)
        """
        ak_pd, ak_cd = self.to_ak(
            *args, point_fields=point_fields, cell_fields=cell_fields
        )
        ak.to_parquet(ak_pd, path_pd, **kwargs)
        ak.to_parquet(ak_cd, path_cd, **kwargs)

    def to_ak(
        self,
        *args,
        point_fields: Optional[Union[Iterable[str], None]] = None,
        cell_fields: Optional[Union[Iterable[str], None]] = None,
        **__,
    ) -> Tuple[ak.Array]:
        """
        Returns the data contained within the mesh as a tuple of two
        Awkward arrays.

        Parameters
        ----------
        point_fields: Iterable[str], Optional
            A list of keys that might identify data in a database for the
            points in the mesh. Default is None.
        cell_fields: Iterable[str], Optional
            A list of keys that might identify data in a database for the
            cells in the mesh. Default is None.

        Example
        -------
        >>> from sigmaepsilon.mesh.downloads import download_stand
        >>> mesh = download_stand(read=True)
        >>> _ = mesh.to_ak(point_fields=mesh.pointdata.fields)
        """
        points = [
            b.pointdata.to_ak(fields=point_fields)
            for b in self.pointblocks(inclusive=True, deep=True)
        ]
        cells = [
            b.celldata.to_ak(fields=cell_fields)
            for b in self.cellblocks(inclusive=True, deep=True)
        ]
        return _concatenate(points), _concatenate(cells)

    def to_lists(
        self,
        *,
        point_fields: Optional[Union[Iterable[str], None]] = None,
        cell_fields: Optional[Union[Iterable[str], None]] = None,
    ) -> Tuple[list]:
        """
        Returns data of the object as a tuple of lists. The first is a list
        of point-related, the other one is cell-related data. Unless specified
        by 'fields', all data is returned from the pointcloud and the related
        cells of the mesh.

        Parameters
        ----------
        point_fields: Iterable[str], Optional
            A list of keys that might identify data in a database for the
            points in the mesh. Default is None.
        cell_fields: Iterable[str], Optional
            A list of keys that might identify data in a database for the
            cells in the mesh. Default is None.

        Example
        -------
        >>> from sigmaepsilon.mesh.downloads import download_stand
        >>> mesh = download_stand(read=True)
        >>> _ = mesh.to_lists(point_fields=mesh.pointdata.fields)
        """
        ak_pd, ak_cd = self.to_ak(point_fields=point_fields, cell_fields=cell_fields)
        return ak_pd.to_list(), ak_cd.to_list()

    @property
    def config(self) -> BlockConfig:
        """
        Returns the configuration of the block, an instance of the `config_class` of
        its class: its attributes (`attrs`), its style (`style`, `backend_styles`,
        `named_styles`) and the metadata of other tools (`meta`).

        The configuration holds only the values set on this block. The values that
        cascade are resolved by :meth:`resolved_attrs` and :meth:`resolved_style`.

        Example
        -------
        >>> from sigmaepsilon.mesh import PolyData
        >>> from sigmaepsilon.mesh.data import Style
        >>> mesh = PolyData()
        >>> mesh["A"] = PolyData()
        >>> mesh.config.attrs.material = "steel"
        >>> mesh.config.style.opacity = 0.5
        >>> mesh.config.backend_styles["matplotlib"] = Style(line_width=1.0)
        >>> mesh.config.meta["axisvm"] = {"domain_id": 12}
        >>> mesh["A"].resolved_attrs().material
        'steel'
        >>> mesh["A"].config.local_values()
        {}
        """
        return self._config

    @config.setter
    def config(self, value: BlockConfig | dict) -> None:
        if not isinstance(value, self.config_class):
            if isinstance(value, BlockConfig):
                value = value.local_values()
            value = self.config_class.model_validate(value)
        self._config = value

    def _config_chain_(self) -> Iterator["PolyData"]:
        """The block itself, then the blocks above it, up to the root."""
        block = self
        while isinstance(block, PolyData):
            yield block
            block = block.parent

    def _resolved_attr_(self, name: str) -> Any:
        """
        Returns the resolved value of one attribute: the value set on the block, or
        for an attribute that cascades, the value set on the nearest block above it,
        or the default.
        """
        attrs = self.config.attrs
        if name in type(attrs).cascading():
            for block in self._config_chain_():
                other = block.config.attrs
                if name in other.model_fields_set and name in type(other).cascading():
                    return getattr(other, name)
        return attrs.get(name)

    def _check_named_style_(self, name: str) -> NoneType:
        """
        Raises a `KeyError` if no block of the subtree, nor a block above it, has the
        named style `name`.
        """
        if name == "default":
            return
        blocks = [*self.blocks(inclusive=True, deep=True), *self._config_chain_()]
        if any(name in block.config.named_styles for block in blocks):
            return
        hint = ""
        if name in _PYVISTA_REPRESENTATIONS:
            hint = (
                "; the representation of PyVista is a backend option, e.g. "
                f"`config.style.backend_options['pyvista'] = {{'style': {name!r}}}`"
            )
        raise KeyError(f"No block of the mesh has a named style {name!r}{hint}")

    def resolved_attrs(self) -> Attrs:
        """
        Returns a new instance of the attributes of the block, with the values that
        cascade resolved: the attributes marked with `Cascade()` that the block
        doesn't set are taken from the nearest block above it that sets them. The
        other attributes and the undeclared keys are those of the block.

        Example
        -------
        >>> from sigmaepsilon.mesh import PolyData
        >>> mesh = PolyData()
        >>> mesh["A"] = PolyData()
        >>> mesh.config.attrs.material = "steel"
        >>> mesh.config.attrs.name = "bridge"
        >>> attrs = mesh["A"].resolved_attrs()
        >>> attrs.material, attrs.name
        ('steel', None)
        >>> mesh["A"].config.attrs.material = None
        >>> mesh["A"].resolved_attrs().material is None
        True
        """
        attrs = self.config.attrs
        values = attrs.local_values()
        ancestors = list(self._config_chain_())[1:]
        for name in type(attrs).cascading() - values.keys():
            for block in ancestors:
                other = block.config.attrs
                if name in other.model_fields_set and name in type(other).cascading():
                    values[name] = getattr(other, name)
                    break
        return type(attrs).model_validate(deepcopy(values))

    def resolved_style(
        self, backend: str | NoneType = None, name: str = "default"
    ) -> Style:
        """
        Returns a new instance of the style of the block, resolved for a backend.

        Each property is looked up, and the first value set wins:

        1. with a `name` other than ``"default"``, in the named style `name` of the
           block, then of each block above it (a block without it is resolved as
           with the default style);
        2. on the block itself, in `backend_styles[backend]`, then in `style`;
        3. on each block above it, up to the root, in the same order;
        4. in the preset of the backend for the cells of the block;
        5. in the default of the style.

        The backend options are merged per option in the same order.

        Parameters
        ----------
        backend: str, Optional
            The plotting backend. The default is the backend a plot uses by default.
        name: str, Optional
            The name of a named style. Default is ``"default"``, the style of the
            block.

        Example
        -------
        >>> from sigmaepsilon.mesh import PolyData
        >>> from sigmaepsilon.mesh.data import Style
        >>> mesh = PolyData()
        >>> mesh["A"] = PolyData()
        >>> mesh.config.style.color = "red"
        >>> mesh.config.backend_styles["matplotlib"] = Style(line_width=1.0)
        >>> mesh["A"].config.style.line_width = 3.0
        >>> mesh["A"].resolved_style("matplotlib").line_width
        3.0
        >>> mesh["A"].resolved_style("matplotlib").color
        'red'
        """
        # pylint: disable=import-outside-toplevel  # `plotting` imports `data`
        from ..plotting.registry import default_backend, get_backend, preset_values

        if backend is None:
            backend = default_backend()
        else:
            get_backend(backend)
        style_class = type(self.config.style)
        properties = style_class.properties()
        chain = list(self._config_chain_())

        sources: list[dict] = []
        if name != "default":
            named = [
                b.config.named_styles[name]
                for b in chain
                if name in b.config.named_styles
            ]
            sources.extend(style.local_values() for style in named)
        for block in chain:
            config = block.config
            if backend in config.backend_styles:
                sources.append(config.backend_styles[backend].local_values())
            sources.append(config.style.local_values())
        if self.celldata is not None:
            sources.append(preset_values(backend, type(self.celldata)))

        values: dict[str, Any] = {}
        options: dict[str, dict[str, Any]] = {}
        for source in sources:
            for key, value in source.items():
                if key == "backend_options":
                    for target, target_options in value.items():
                        merged = options.setdefault(target, {})
                        for option, option_value in target_options.items():
                            merged.setdefault(option, option_value)
                elif key in properties:
                    values.setdefault(key, value)
        if options:
            values["backend_options"] = options
        return style_class.model_validate(deepcopy(values))

    @property
    def pim(self) -> IndexManager | NoneType:
        """
        Deprecated. The ids of the points are computed from the blocks since 3.8; it
        returns an index manager that hands out the ids after the last point of the
        mesh, on the root only.
        """
        warn_deprecated("PolyData.pim", "PolyData.pointdata.id")
        if not self.is_root():
            return None
        n = sum(len(b.pointdata) for b in self.pointblocks(inclusive=True))
        return IndexManager(start=n)

    @property
    def cim(self) -> IndexManager | NoneType:
        """
        Deprecated. The ids of the cells are computed from the blocks since 3.8; it
        returns an index manager that hands out the ids after the last cell of the
        mesh, on the root only.
        """
        warn_deprecated("PolyData.cim", "PolyData.id")
        if not self.is_root():
            return None
        return IndexManager(start=self.number_of_cells())

    def _clear_cache_(self) -> NoneType:
        """Drops the results cached on the root, after the data of a block changed."""
        if "_cache_" not in self.__dict__:
            return  # still being created
        root = self.root
        if "_cache_" in root.__dict__:
            root.__dict__["_cache_"] = {}

    def _cached(self, key: Hashable, compute: Callable[[], Any]) -> Any:
        """
        Returns `compute()`, cached on the root while the mesh is locked.
        """
        root = self.root
        if not root.locked:
            return compute()
        cache = root.__dict__.setdefault("_cache_", {})
        if key not in cache:
            cache[key] = compute()
        return cache[key]

    def _offsets_(self, items: str) -> dict[int, int]:
        """
        The offsets of the ids of the blocks of the mesh, by the `id()` of the
        blocks: the number of points or cells of the blocks before them, in tree
        order.
        """

        def compute() -> dict[int, int]:
            root = self.root
            if items == "cells":
                blocks = ((b, b.celldata) for b in root.cellblocks(inclusive=True))
            else:
                blocks = ((b, b.pointdata) for b in root.pointblocks(inclusive=True))
            offsets, n = {}, 0
            for block, data in blocks:
                offsets[id(block)] = n
                n += len(data)
            return offsets

        return self._cached(("offsets", items), compute)

    def _id_offset_(self, data: PointData | CellData) -> int | NoneType:
        """
        The offset of the ids of the point or cell data of this block. Cell data
        that has this block as its container, such as a view of the cells that a
        package makes, has the ids of the cells of the block.
        """
        if data is self.pointdata:
            return self._offsets_("points").get(id(self))
        if data is self.celldata or getattr(data, "_cell_data_", False):
            if self.celldata is None or len(data) != len(self.celldata):
                return None
            return self._offsets_("cells").get(id(self))
        return None

    @property
    def parent(self: PolyDataT) -> PolyDataT:
        """Returns the parent of the object."""
        return self._parent

    @parent.setter
    def parent(self, value: PolyDataT) -> None:
        """Sets the parent."""
        self._parent = value

    def is_source(self, key: str | NoneType = None) -> bool:
        """
        Returns `True`, if the object is a valid source of data
        specified by `key`.

        Parameters
        ----------
        key: str
            A valid key to the PointData of the mesh. If not specified
            the key is the key used for storing coorindates.
        """
        if self.pointdata is None:
            return False
        if key is None:
            return self.pointdata.has_x
        return key in self.pointdata.fields

    def source(
        self, key: str | NoneType = None
    ) -> Union[PDP[PointDataT, CellDataT], None]:
        """
        Returns the closest (going upwards in the hierarchy) block that holds
        on to data with a certain field name. If called without arguments,
        it is looking for a block with a valid pointcloud, definition, otherwise
        the field specified by the argument `key`.

        Parameters
        ----------
        key: str
            A valid key in any of the blocks with data. Default is None.
        """
        if self.is_source(key):
            return self
        else:
            if self.is_root():
                return None
            else:
                return self.parent.source(key=key)

    def blocks(
        self: PolyDataT,
        *,
        inclusive: bool = False,
        blocktype: Any = None,
        deep: bool = True,
        **__,
    ) -> Generator[PolyDataT, None, None]:
        """
        Returns an iterable over nested blocks.

        Parameters
        ----------
        inclusive: bool, Optional
            Whether to include the object the call was made upon.
            Default is False.
        blocktype: Any, Optional
            A required type. Default is None, which means theat all
            subclasses of the PolyData class are accepted. Default is None.
        deep: bool, Optional
            If True, parsing goes into deep levels. If False, only the level
            of the current object is handled.

        Yields
        ------
        PolyData
            A PolyData instance. The actual type depends on the 'blocktype'
            parameter.
        """
        dtype = PolyData if blocktype is None else blocktype
        return self.containers(inclusive=inclusive, dtype=dtype, deep=deep)

    def pointblocks(
        self, *args, **kwargs
    ) -> Generator[PDP[PointDataT, CellDataT], None, None]:
        """
        Returns an iterable over blocks with PointData. All arguments
        are forwarded to :func:`blocks`.

        Yields
        ------
        Any
            A PolyData instance with a PointData.

        See also
        --------
        :func:`blocks`
        :class:`~sigmaepsilon.mesh.data.pointdata.PointData`
        """
        return filter(lambda i: i.pointdata is not None, self.blocks(*args, **kwargs))

    def cellblocks(
        self, *args, **kwargs
    ) -> Generator[PDP[PointDataT, CellDataT], None, None]:
        """
        Returns an iterable over blocks with CellData. All arguments
        are forwarded to :func:`blocks`.

        Yields
        ------
        Any
            A CellData instance with a CellData.

        See also
        --------
        :func:`blocks`
        :class:`~sigmaepsilon.mesh.data.celldata.CellData`
        """
        return filter(lambda i: i.celldata is not None, self.blocks(*args, **kwargs))

    @property
    def point_fields(self) -> Iterable[str]:
        """
        Returns the fields of all the pointdata of the object.

        Returns
        -------
        numpy.ndarray
            NumPy array of data keys.
        """
        pointblocks = list(self.pointblocks())
        m = map(lambda pb: pb.pointdata.fields, pointblocks)
        return np.unique(np.array(list(m)).flatten())

    @property
    def cell_fields(self) -> Iterable[str]:
        """
        Returns the fields of all the celldata of the object.

        Returns
        -------
        numpy.ndarray
            NumPy array of data keys.
        """
        cellblocks = list(self.cellblocks())
        m = map(lambda cb: cb.celldata.fields, cellblocks)
        return np.unique(np.array(list(m)).flatten())

    @property
    def frame(self) -> FrameLike:
        """Returns the frame of the underlying pointcloud."""
        result = None

        if self.pointdata is not None:
            if self.pointdata.has_x:
                result = self.pointdata.frame

        if result is None:
            if self.parent is not None:
                result = self.parent.frame

        # If the frame is still None, it means that the entire mesh
        # has no frame, not even the root object. In this case we assign
        # a default frame to the root.
        if result is None:
            result = CartesianFrame()

        return result

    def _reset_point_data(self):
        self.pointdata = None
        self.cell_index_manager = None

    def _reset_cell_data(self):
        self.celldata = None
        self.celltype = None

    def rewire(
        self: PolyDataT,
        deep: bool = True,
        imap: ndarray | NoneType = None,
        invert: bool = False,
    ) -> PolyDataT:
        """
        Rewires topology according to the index mapping of the source object.

        Parameters
        ----------
        deep: bool, Optional
            If `True`, the action propagates down. Default is True.
        imap: numpy.ndarray, Optional
            Index mapper. Either provided as a numpy array, or it gets
            fetched from the database. Default is None.
        invert: bool, Optional
            A flag to indicate wether the provided index map should be
            inverted or not. Default is False.

        Notes
        -----
        Unless node numbering was modified, subsequent executions have
        no effect after once called.

        Returns
        -------
        :class:`~sigmaepsilon.mesh.polydata.PolyData`
            Returnes the object instance for continuitation.
        """
        if not deep:
            if self.celldata is not None:
                if imap is not None:
                    self.celldata.rewire(imap=imap, invert=invert)
                else:
                    imap = self.source().pointdata.id
                    self.celldata.rewire(imap=imap, invert=False)
        else:
            if imap is not None:
                [
                    cb.rewire(imap=imap, deep=False, invert=invert)
                    for cb in self.cellblocks(inclusive=True)
                ]
            else:
                [
                    cb.rewire(deep=False, invert=invert)
                    for cb in self.cellblocks(inclusive=True)
                ]
        return self

    def to_standard_form(
        self: PolyDataT,
        inplace: bool = True,
        default_point_fields: dict | NoneType = None,
        default_cell_fields: dict | NoneType = None,
    ) -> PolyDataT:
        """
        Transforms the problem to standard form, which means
        a centralized pointdata and regular cell indices.

        Notes
        -----
        Some operation might work better if the layout of the mesh
        admits the standard form.

        Parameters
        ----------
        inplace: bool, Optional
            Performs the operations inplace. Default is True.
        default_point_fields: dict, Optional
            A dictionary to define default values for missing fields
            for point related data. If not specified, the default
            is `numpy.nan`.
        default_cell_fields: dict, Optional
            A dictionary to define default values for missing fields
            for cell related data. If not specified, the default
            is `numpy.nan`.
        """
        assert self.is_root(), "This must be called on he root object!"

        if not inplace:
            return deepcopy(self).to_standard_form(inplace=True)

        # merge points and point related data
        # + decorate the points with globally unique ids
        dpf = defaultdict(lambda: np.nan)
        if isinstance(default_point_fields, dict):
            dpf.update(default_point_fields)

        pointtype = self.pointdata_class
        pointblocks = list(self.pointblocks(inclusive=True, deep=True))
        m = map(lambda pb: pb.pointdata.fields, pointblocks)
        fields = set(np.concatenate(list(m))) - {"id"}
        frame = self.frame

        # the global ids of the points of every source, before they are merged
        point_ids = {id(pb): pb.pointdata.id for pb in pointblocks}

        data = {f: [] for f in fields}
        for pb in pointblocks:
            pb.pointdata.x = PointCloud(pb.pointdata.x, frame=pb.frame).show(frame)
            for f in fields:
                if f in pb.pointdata.fields:
                    data[f].append(np.asarray(pb.pointdata._export_read(f)))
                else:
                    fill = _fill_value(pointtype, f, dpf)
                    data[f].append(np.full(len(pb.pointdata), fill))

        X = np.concatenate(data.pop("x"), axis=0)

        pointdata = pointtype(x=X, frame=frame, container=self)
        for f in data.keys():
            pointdata._export_write(f, np.concatenate(data[f], axis=0))
        self.pointdata = pointdata

        # merge cells and cell related data
        # + rewire the topology based on the ids set in the previous block
        dcf = defaultdict(lambda: np.nan)
        if isinstance(default_cell_fields, dict):
            dcf.update(default_cell_fields)

        cellblocks = list(self.cellblocks(inclusive=True, deep=True))
        m = map(lambda pb: pb.celldata.fields, cellblocks)
        fields = set(np.concatenate(list(m))) - {"id"}
        sources = [id(cb.source()) for cb in cellblocks]
        for cb, source in zip(cellblocks, sources):
            if "frames" in fields and not cb.celldata.has_frames:
                # the frames the cell type computes, before the topology is rewired
                cb.celldata._frame_storage_()
            cb.rewire(deep=False, imap=point_ids[source])
            for f in fields:
                if f not in cb.celldata.fields:
                    fill = _fill_value(type(cb.celldata), f, dcf)
                    cb.celldata._export_write(f, np.full(len(cb.celldata), fill))
            cb.celldata.pointdata = None

        # free resources
        for pb in self.pointblocks(inclusive=False, deep=True):
            pb._reset_point_data()

        return self

    def points(
        self, *, return_inds: bool = False, from_cells: bool = False
    ) -> PointCloud:
        """
        Returns the points as a :class:`~sigmaepsilon.mesh.space.pointcloud.PointCloud` instance.

        Notes
        -----
        Opposed to :func:`coords`, which returns the coordiantes, it returns
        the points of a mesh as vectors.

        See Also
        --------
        :func:`coords`

        Returns
        -------
        :class:`~sigmaepsilon.mesh.space.pointcloud.PointCloud`
        """
        global_frame = self.root.frame

        if from_cells:
            inds_ = np.unique(self.topology())
            x, inds = self.root.points(from_cells=False, return_inds=True)
            imap = inds_to_invmap_as_dict(inds)
            inds = remap_topo_1d(inds_, imap)
            coords, inds = x[inds, :], inds_
            pointcloud_class = type(x)
        else:
            pointcloud_class = self._pointcloud_class_
            coords, inds = [], []
            for pb in self.pointblocks(inclusive=True):
                if pointcloud_class is None:
                    pointcloud_class = pb.pointdata.pointcloud_class
                coords.append(pb.pointdata.pointcloud().show(global_frame))
                inds.append(pb.pointdata.id)

            if len(coords) == 0:  # pragma: no cover
                raise Exception("There are no points belonging to this block")

            coords = np.vstack(list(coords))
            inds = np.concatenate(inds).astype(int)

        points = pointcloud_class(coords, frame=global_frame, inds=inds)

        if return_inds:
            return points, inds
        return points

    def coords(
        self,
        *args,
        return_inds: bool = False,
        from_cells: bool = False,
        **kwargs,
    ) -> ndarray:
        """
        Returns the coordinates as an array.

        Parameters
        ----------
        return_inds: bool, Optional
            Returns the indices of the points. Default is False.
        from_cells: bool, Optional
            If there is no pointdata attached to the current block, the
            points of the sublevels of the mesh can be gathered from cell
            information. Default is False.

        Returns
        -------
        numpy.ndarray
        """
        if return_inds:
            p, inds = self.points(return_inds=True, from_cells=from_cells)
            return p.show(*args, **kwargs), inds
        else:
            return self.points(from_cells=from_cells).show(*args, **kwargs)

    def bounds(self, *args, **kwargs) -> list:
        """
        Returns the bounds of the mesh.

        Example
        -------
        >>> from sigmaepsilon.mesh.downloads import download_stand
        >>> pd = download_stand(read=True)
        >>> bounds = pd.bounds()
        """
        c = self.coords(*args, **kwargs)
        return [minmax(c[:, 0]), minmax(c[:, 1]), minmax(c[:, 2])]

    def is_2d_mesh(self) -> bool:
        """
        Returns true if the mesh is a 2-dimensional, ie. it only contains 2 dimensional
        cells.
        """
        blocks = self.cellblocks(inclusive=True)
        m = map(lambda b: b.celldata.Geometry.number_of_spatial_dimensions, blocks)
        return np.all(np.array(list(m)) == 2)

    def surface_normals(self, *args, **kwargs) -> ndarray:
        """
        Retuns the surface normals as a 2d numpy array.

        .. versionadded:: 2.3.0

        Note
        ----
        It only works in cases where the call to `surface` returns a mesh
        with a `normals` method, like a `Trimesh` instance.
        """
        return self.surface(*args, **kwargs).celldata.normals()

    def surface_centers(self, *args, **kwargs) -> ndarray:
        """
        Retuns the surface centers as a 3d numpy array.

        .. versionadded:: 2.3.0

        Note
        ----
        It only works in cases where the call to `surface` returns a mesh
        with a `normals` method, like a `Trimesh` instance.
        """
        return self.surface(*args, **kwargs).centers()

    @property
    def is_surface(self: PolyDataT) -> bool:
        blocks: Iterable[PolyData] = list(self.cellblocks(inclusive=True))
        if not len(blocks) == 1:
            return False
        cell_data: CellDataProtocol = blocks[0].celldata
        if not cell_data.Geometry.number_of_spatial_dimensions == 2:
            return False
        return True

    def surface(self: PolyDataT, mesh_class: PolyDataT | NoneType = None) -> PolyDataT:
        """
        Returns the surface of the mesh as another `PolyData` instance.

        Parameters
        ----------
        mesh_class: type[PolyData], Optional
            The class of the resulting mesh instance.
            The default is :class:`sigmaepsilon.mesh.PolyData`.

            .. versionadded:: 2.3.0
        """
        if self.is_surface:
            return self

        if mesh_class is None:
            mesh_class = PolyData

        blocks = list(self.cellblocks(inclusive=True))
        source = self.source()
        coords = source.coords()
        frame = source.frame

        triangles = []
        for block in blocks:
            NDIM = block.celldata.Geometry.number_of_spatial_dimensions
            assert NDIM == 3, "This is only for 3d cells."
            triangles.append(block.celldata.extract_surface(detach=False)[-1])
        triangles = np.vstack(triangles)

        if len(blocks) > 1:
            _, indices = np.unique(triangles, axis=0, return_index=True)
            triangles = triangles[indices]

        # the frames are in the ambient frame, the points in the frame of the source
        frames = frames_of_surfaces(coords, triangles)

        pointtype = self.pointdata_class
        pd = pointtype(x=source.points().show(frame), frame=frame)
        cd = Triangle(topology=triangles, pointdata=pd, frames=frames)

        return mesh_class(pd, cd)

    @cascade(reduce="topology")
    def _shifted_topology_(self, shift: int) -> ndarray:
        cells = self.celldata
        return cells.connectivity + (self._point_offset_() - shift)

    def _point_offset_(self) -> int:
        """The offset of the point ids of the source of the cells of this block."""
        source = self.source()
        if source is None:
            return 0
        return self._offsets_("points").get(id(source), 0)

    def _local_topology_(self, **filters) -> TopologyArray:
        """
        The topology of the cells of the subtree in the indices of the rows of
        `self.coords()`, the points of the subtree.
        """
        first = next(iter(self.pointblocks(inclusive=True)), None)
        shift = 0 if first is None else self._offsets_("points").get(id(first), 0)
        # pylint: disable=unexpected-keyword-arg  # the keywords of @cascade
        return self._shifted_topology_(shift, **filters)

    def topology(
        self,
        *,
        return_inds: bool = False,
        blocktype: Any = None,
        deep: bool = True,
    ) -> TopologyArray:
        """
        Returns the topology of the cells of the subtree, in global point ids.

        The stored topology of a block holds indices into the points of its source.
        The global ids add the offset of the source, the number of points of the
        blocks before it, so the result indexes ``self.root.coords()`` also when the
        subtree spans several point clouds. The rows follow the cells in tree order,
        the order of :attr:`id`.

        Parameters
        ----------
        return_inds: bool, Optional
            Returns the ids of the cells too. Default is False.
        blocktype: Any, Optional
            Only the blocks of this type, see :func:`cellblocks`. Default is None.
        deep: bool, Optional
            Whether to go below the children of the block, see :func:`cellblocks`.
            Default is True.

        Returns
        -------
        :class:`~sigmaepsilon.mesh.topoarray.TopologyArray`
            A `JaggedArray`, even if every cell has the same number of nodes;
            `to_numpy()` converts a regular one.
        """
        filters = dict(blocktype=blocktype, deep=deep)
        # pylint: disable=unexpected-keyword-arg  # the keywords of @cascade
        topo = self._shifted_topology_(0, **filters)
        if return_inds:
            return topo, self._cell_ids_(**filters)
        return topo

    @cascade(reduce="concat")
    def _cell_ids_(self) -> ndarray:
        return self.celldata.id

    @property
    def id(self) -> ndarray:
        """
        The global ids of the cells of the subtree, in tree order: depth first, in
        the order of insertion. A block without cells of its own has the ids of
        the cells below it.

        Examples
        --------
        >>> import numpy as np
        >>> from sigmaepsilon.mesh import PolyData, PointData
        >>> from sigmaepsilon.mesh.cells import L2
        >>> x = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]])
        >>> mesh = PolyData(PointData(x=x))
        >>> mesh["A"] = PolyData(L2(topology=np.array([[0, 1]]), A=1.0))
        >>> mesh["B"] = PolyData(L2(topology=np.array([[1, 2], [0, 2]]), A=1.0))
        >>> mesh.id.tolist(), mesh["B"].id.tolist()
        ([0, 1, 2], [1, 2])
        """
        return self._cell_ids_().astype(np.int64, copy=False)

    def cell_ids(self) -> ndarray:
        """
        Returns the ids of the cells along the walk.

        .. deprecated:: 3.8
            Use :attr:`id`.
        """
        warn_deprecated("PolyData.cell_ids()", "PolyData.id")
        return self.id

    @cascade(reduce="concat")
    def _celltypes_(self) -> ndarray:
        return np.full(len(self.celldata), self.celldata.label)

    def celltypes(self, *, blocktype: Any = None, deep: bool = True) -> ndarray:
        """
        Returns the label of the cell type of each cell of the subtree, in tree
        order, so that a result over blocks of several cell types can be split by
        type.

        Examples
        --------
        >>> import numpy as np
        >>> from sigmaepsilon.mesh import PolyData, PointData
        >>> from sigmaepsilon.mesh.cells import L2, T3
        >>> x = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
        >>> mesh = PolyData(PointData(x=x))
        >>> mesh["Lines"] = PolyData(L2(topology=np.array([[0, 1]]), A=1.0))
        >>> mesh["Faces"] = PolyData(T3(topology=np.array([[0, 1, 2]]), t=1.0))
        >>> mesh.celltypes().tolist()
        ['L2', 'T3']
        """
        # pylint: disable=unexpected-keyword-arg  # the keywords of @cascade
        result = self._celltypes_(blocktype=blocktype, deep=deep)
        return result.astype(str, copy=False)

    def cell_field(
        self,
        name: str,
        *,
        missing: str = "raise",
        fill_value: Any = None,
        blocktype: Any = None,
        deep: bool = True,
    ) -> ndarray | JaggedArray:
        """
        Returns a field of the cells of the subtree, one row per cell in tree order.

        The field is a core field or a user field of the cell data of the blocks;
        the blocks that have it must agree on its spec (kind, location, dtype and
        shape of the components).

        Parameters
        ----------
        name: str
            The name of the field.
        missing: str, Optional
            What to do with the blocks without the field: ``"raise"`` raises a
            `KeyError` naming the first of them, ``"fill"`` gives their cells
            `fill_value`. Default is ``"raise"``.
        fill_value: Any, Optional
            The value of the cells of the blocks without the field. The default
            is the default of the spec of the field, or `NaN` for floats. It must
            cast to the dtype of the field, so an integer field needs one.
            Default is None.
        blocktype, deep: Optional
            The filters of :func:`cellblocks`.

        Returns
        -------
        numpy.ndarray or JaggedArray
            A `JaggedArray` if the rows have a different shape in some blocks,
            such as a field with a value for each node over blocks of different
            cell types.

        Examples
        --------
        >>> import numpy as np
        >>> from sigmaepsilon.mesh import PolyData, PointData
        >>> from sigmaepsilon.mesh.cells import L2
        >>> x = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]])
        >>> mesh = PolyData(PointData(x=x))
        >>> mesh["A"] = PolyData(L2(topology=np.array([[0, 1]]), A=1.0))
        >>> mesh["B"] = PolyData(L2(topology=np.array([[1, 2]]), A=1.0))
        >>> mesh["A"].celldata["load"] = np.array([2.0])
        >>> mesh.cell_field("load", missing="fill").tolist()
        [2.0, nan]
        """
        if missing not in ("raise", "fill"):
            raise ValueError(f"'missing' must be 'raise' or 'fill', got {missing!r}")
        if name == "id":
            # pylint: disable=unexpected-keyword-arg  # the keywords of @cascade
            return self._cell_ids_(blocktype=blocktype, deep=deep)
        blocks = list(self.cellblocks(inclusive=True, blocktype=blocktype, deep=deep))
        values, spec, reference = [], None, None
        for block in blocks:
            cells = block.celldata
            for view in (cells.core, cells.data):
                if name in view:
                    break
            else:
                if missing == "raise":
                    raise KeyError(
                        f"block {_block_name(block)}: the cells have no field {name!r}"
                    )
                values.append(None)
                continue
            block_spec = view.spec(name)
            if spec is None:
                spec, reference = block_spec, block
            elif _spec_key(block_spec) != _spec_key(spec):
                raise ValueError(
                    f"the field {name!r} of block {_block_name(block)} doesn't agree "
                    f"with the one of block {_block_name(reference)}: "
                    f"{block_spec} and {spec}"
                )
            values.append(np.asarray(view[name]))
        if spec is None:
            raise KeyError(f"no block of the subtree has a cell field {name!r}")
        row = next(v for v in values if v is not None).shape[1:]
        for i, (block, value) in enumerate(zip(blocks, values)):
            if value is None:
                values[i] = _filled_rows(block.celldata, spec, row, fill_value, name)
        if len(set(v.shape[1:] for v in values)) == 1:
            return np.concatenate(values)
        return jagged_rows(values)

    def cell_indices(self) -> ndarray:  # pragma: no cover
        """
        Returns the indices of the cells along the walk.
        """
        warnings.warn(
            "The method 'cell_indices' is deprecated and will be removed in a future version. "
            "Use 'id' instead.",
            DeprecationWarning,
        )
        return self.id

    def detach(self: PolyDataT, nummrg: bool = False) -> PolyDataT:
        """
        Returns a detached version of the mesh.

        Parameters
        ----------
        nummrg: bool, Optional
            If True, merges node numbering. Default is False.
        """
        s: PolyData = self.source()
        polydata = PolyData(s.pointdata)
        l0 = len(self.address)

        if self.celldata is not None:
            db = deepcopy(self.celldata)
            cd = self.celltype(container=polydata, db=db)
            polydata.celldata = cd
            polydata.celltype = self.celltype

        for cb in self.cellblocks(inclusive=False):
            addr = cb.address
            if len(addr) > l0:
                db = deepcopy(cb.celldata)
                cd = cb.celltype(container=polydata, db=db)
                assert cd is not None
                polydata[addr[l0:]] = PolyData(None, cd)
                assert polydata[addr[l0:]].celldata is not None

        if nummrg:
            polydata.nummrg()

        return polydata

    def nummrg(self: PolyDataT) -> PolyDataT:
        """
        Merges node numbering.
        """
        assert self.is_root(), "This must be called on he root object!"
        topo = self.topology()
        inds = np.unique(topo)
        pointtype = self.pointdata_class
        self.pointdata = pointtype(db=self.pointdata._take(inds))
        imap = inds_to_invmap_as_dict(inds)
        [cb.rewire(imap=imap) for cb in self.cellblocks(inclusive=True)]
        return self

    def move(
        self: PolyDataT,
        v: VectorLike,
        frame: FrameLike | NoneType = None,
        inplace: bool = True,
    ) -> PolyDataT:
        """
        Moves and returns the object or a deep copy of it.

        Parameters
        ----------
        v: VectorLike, Optional
            A vector describing a translation.
        frame: :class:`~sigmaepsilon.math.linalg.FrameLike`, Optional
            If `v` is only an array, this can be used to specify
            a frame in which the components should be understood.
        inplace: bool, Optional
            If True, the transformation is done on the instance, otherwise
            a deep copy is created first. Default is True.

        Examples
        --------
        Download the Stanford bunny and move it along global X:

        >>> from sigmaepsilon.mesh.downloads import download_bunny
        >>> import numpy as np
        >>> bunny = download_bunny(tetra=False, read=True)
        >>> bunny.move([0.2, 0, 0])
        PolyData({5: PolyData({})})
        """
        subject = self if inplace else self.deepcopy()
        if subject.is_source():
            pc = subject.points()
            pc.move(v, frame)
            subject.pointdata.x = pc.array
        else:  # pragma: no cover
            raise Exception("This is only for blocks with a point source.")
        return subject

    def rotate(self: PolyDataT, *args, inplace: bool = True, **kwargs) -> PolyDataT:
        """
        Rotates and returns the object. Positional and keyword arguments
        not listed here are forwarded to :class:`sigmaepsilon.math.linalg.frame.ReferenceFrame`

        .. deprecated:: 3.8
            Removed in 4.0. It turns the points and the frames of the cells, but no
            data given in them. Rotate the coordinates before building the mesh,
            for example with :meth:`~sigmaepsilon.mesh.space.PointCloud.rotate`.

        Parameters
        ----------
        *args
            Forwarded to :class:`sigmaepsilon.math.linalg.frame.ReferenceFrame`.
        inplace: bool, Optional
            If True, the transformation is done on the instance, otherwise
            a deep copy is created first. Default is True.
        **kwargs
            Forwarded to :class:`sigmaepsilon.math.linalg.frame.ReferenceFrame`.

        Examples
        --------
        Download the Stanford bunny and rotate it about global Z with 90 degrees:

        >>> from sigmaepsilon.mesh.downloads import download_bunny
        >>> import numpy as np
        >>> bunny = download_bunny(tetra=False, read=True)
        >>> import warnings
        >>> with warnings.catch_warnings():
        ...     warnings.simplefilter("ignore", DeprecationWarning)
        ...     bunny.rotate("Space", [0, 0, np.pi/2], "xyz")
        PolyData({5: PolyData({})})

        """
        _warn_rotation("rotate")
        subject = self if inplace else self.deepcopy()

        if subject.is_source():
            pc = subject.points()
            source = subject
        else:  # pragma: no cover
            raise Exception("This is only for blocks with a point source.")

        pc.rotate(*args, **kwargs)
        subject._rotate_attached_cells_(*args, **kwargs)
        source.pointdata.x = pc.show(subject.frame)

        return subject

    def spin(self: PolyDataT, *args, inplace: bool = True, **kwargs) -> PolyDataT:
        """
        Like rotate, but rotation happens around centroidal axes. Positional and keyword
        arguments not listed here are forwarded to :class:`sigmaepsilon.math.linalg.frame.ReferenceFrame`

        .. deprecated:: 3.8
            Removed in 4.0, like :meth:`rotate`.

        Parameters
        ----------
        *args
            Forwarded to :class:`sigmaepsilon.math.linalg.frame.ReferenceFrame`.
        inplace: bool, Optional
            If True, the transformation is done on the instance, otherwise
            a deep copy is created first. Default is True.
        **kwargs
            Forwarded to :class:`sigmaepsilon.math.linalg.frame.ReferenceFrame`.

        Examples
        --------
        Download the Stanford bunny and spin it about global Z with 90 degrees:

        >>> from sigmaepsilon.mesh.downloads import download_bunny
        >>> import numpy as np
        >>> bunny = download_bunny(tetra=False, read=True)
        >>> import warnings
        >>> with warnings.catch_warnings():
        ...     warnings.simplefilter("ignore", DeprecationWarning)
        ...     bunny.spin("Space", [0, 0, np.pi/2], "xyz")
        PolyData({5: PolyData({})})

        """
        _warn_rotation("spin")
        subject = self if inplace else self.deepcopy()

        if subject.is_source():
            pc = subject.points()
            source = subject
        else:  # pragma: no cover
            raise Exception("This is only for blocks with a point source.")

        center = pc.center()
        pc.centralize()
        pc.rotate(*args, **kwargs)
        pc.move(center)
        subject._rotate_attached_cells_(*args, **kwargs)
        source.pointdata.x = pc.show(subject.frame)

        return subject

    def cells_at_nodes(self, *args, **kwargs) -> Iterable:
        """
        Returns the neighbouring cells of nodes.

        Returns
        -------
        object
            Some kind of iterable, depending on the inputs.
            See the docs below for further details.

        See Also
        --------
        :func:`cells_at_nodes`
        """
        topo = self._local_topology_()

        if isinstance(topo, TopologyArray):
            if topo.is_jagged():
                topo = topo.to_csr()
            else:
                topo = topo.to_numpy()

        return cells_at_nodes(topo, *args, **kwargs)

    def cells_around_cells(
        self, radius: float, frmt: str = "dict"
    ) -> Union[JaggedArray, csr_matrix, dict]:
        """
        Returns the neares cells to cells.

        Parameters
        ----------
        radius: float
            The influence radius of a point.
        frmt: str, Optional
            A string specifying the type of the result. Valid
            options are 'jagged', 'csr' and 'dict'.

        See Also
        --------
        :func:`cells_around`
        """
        return cells_around(self.centers(), radius, frmt=frmt)

    def nodal_adjacency(self, *args, **kwargs) -> Any:
        """
        Returns the nodal adjecency matrix.

        Parameters
        ----------
        frmt: str
            A string specifying the output format. Valid options are
            'jagged', 'csr', 'nx' and 'scipy-csr'. See below for the details on the
            returned object.
        assume_regular: bool
            If the topology is regular, you can gain some speed with providing
            it as `True`. Default is `False`.
        """
        # FIXME This doesn't work with Awkward arrays.
        topo = self._local_topology_().to_numpy()

        if isinstance(topo, ak.Array):
            topo = ak.values_astype(topo, "int64")
        else:
            assert isinstance(topo, ndarray)
            topo = topo.astype(np.int64)

        return nodal_adjacency(topo, *args, **kwargs)

    def nodal_adjacency_matrix(self, assume_regular: bool = False) -> spmatrix:
        """
        Returns the nodal adjecency information as a SciPy CSR matrix.

        Parameters
        ----------
        assume_regular: bool
            If the topology is regular, you can gain some speed with providing
            it as `True`. Default is `False`.

            .. versionadded:: 2.3.0

        Returns
        -------
        scipy.sparse.spmatrix
        """
        return self.nodal_adjacency(frmt="scipy-csr", assume_regular=assume_regular)

    def nodal_neighbourhood_matrix(self) -> csr_scipy:
        """
        Returns a sparse SciPy CSR matrix as a representation of the first order
        neighbourhood structure of the mesh.

        The [i, j] entry of the returned matrix is 1 if points i and j are
        neighbours (they share a cell) 0 if they are not. Points are not considered
        to be neighbours of themselfes, therefore entries in the main diagonal are zero.

        .. versionadded:: 2.3.0
        """
        adj: spmatrix = self.nodal_adjacency_matrix()
        adj_csr = csr_scipy(adj - scipy_diags(adj.diagonal(), dtype=float))
        adj_csr.sum_duplicates()
        adj_csr.eliminate_zeros()
        return adj_csr

    @cascade(reduce="count")
    def number_of_cells(self) -> int:
        """Returns the number of cells of the subtree."""
        return len(self.celldata)

    def number_of_points(self) -> int:
        """Returns the number of points in the mesh."""
        return len(self.source().pointdata)

    @cascade(reduce="ragged")
    def cells_coords(self) -> ndarray | JaggedArray:
        """
        Returns the coordinates of the nodes of the cells of the subtree, in the
        frame of the root, with shape `(nE, nNE, nD)`. Over blocks with a different
        number of nodes per cell, it is a `JaggedArray` of type `nE * var * nD`.
        """
        coords = self.source().coords()
        return cells_coords(coords, self.celldata.connectivity)

    def center(self, target: FrameLike | NoneType = None) -> ndarray:
        """
        Returns the center of the mesh.

        Parameters
        ----------
        target: :class:`~sigmaepsilon.math.linalg.FrameLike`, Optional
            The target frame in which the returned coordinates are to be understood.
            A `None` value means the frame the mesh is embedded in. Default is None.

        Returns
        -------
        numpy.ndarray
            A one dimensional float array.
        """
        centers = self.centers(target)
        return np.array(
            [np.mean(centers[:, i]) for i in range(centers.shape[1])],
            dtype=centers.dtype,
        )

    @cascade(reduce="concat")
    def _centers_(self) -> ndarray:
        return cell_centers_bulk(self.source().coords(), self.celldata.connectivity)

    def centers(
        self,
        target: FrameLike | NoneType = None,
        *,
        blocktype: Any = None,
        deep: bool = True,
    ) -> ndarray:
        """
        Returns the centers of the cells of the subtree, one row per cell in tree
        order.

        Parameters
        ----------
        target: :class:`~sigmaepsilon.math.linalg.FrameLike`, Optional
            The target frame in which the returned coordinates are to be understood.
            A `None` value means the frame of the root. Default is None.
        blocktype, deep: Optional
            The filters of :func:`cellblocks`.

        Returns
        -------
        numpy.ndarray
            A 2 dimensional float array.
        """
        # pylint: disable=unexpected-keyword-arg  # the keywords of @cascade
        centers = self._centers_(blocktype=blocktype, deep=deep)
        if target:
            pc = PointCloud(centers, frame=self.root.frame)
            centers = pc.show(target)
        return centers

    def centralize(
        self: PolyDataT,
        target: FrameLike | NoneType = None,
        inplace: bool = True,
        axes: Iterable[int] | NoneType = None,
    ) -> PolyDataT:
        """
        Moves all the meshes that belong to the same source such that the current object's
        center will be at the origin of its embedding frame.

        Parameters
        ----------
        target: :class:`~sigmaepsilon.math.linalg.FrameLike`, Optional
            The target frame the mesh should be central to. A `None` value
            means the frame the mesh is embedded in. Default is True.
        inplace: bool, Optional
            If True, the transformation is done on the instance, otherwise
            a deep copy is created first. Default is True.
        axes: Iterable[int], Optional
            The axes on which centralization is to be performed. A `None` value
            means all axes. For instance providing `axes=[2]` would only centralize
            coordinates in Z direction. Default is None.

        Notes
        -----
        This operation changes the coordinates of all blocks that belong to the same
        pointcloud as the object the function is called on.
        """
        subject = self if inplace else self.deepcopy()
        source = subject.source()
        target = source.frame if target is None else target
        center = self.center(target)
        if axes is not None:
            all_axes = set([0, 1, 2])
            input_axes = set(axes)
            missing_axes = list(all_axes - input_axes)
            center[missing_axes] = 0.0
        for block in source.pointblocks(inclusive=True):
            block_points = block.pointdata.x
            block.pointdata.x = block_points - center
        return subject

    def k_nearest_cell_neighbours(
        self, k, *args, knn_options: dict | NoneType = None, **kwargs
    ):
        """
        Returns the k closest neighbours of the cells of the mesh, based
        on the centers of each cell.

        The argument `knn_options` is passed to the KNN search algorithm,
        the rest to the `centers` function of the mesh.

        Examples
        --------
        >>> from sigmaepsilon.mesh.grid import grid
        >>> from sigmaepsilon.mesh import KNN
        >>> size = 80, 60, 20
        >>> shape = 10, 8, 4
        >>> X, _ = grid(size=size, shape=shape, eshape='H8')
        >>> i = KNN(X, X, k=3, max_distance=10.0)

        See Also
        --------
        :func:`KNN`
        """
        c = self.centers(*args, **kwargs)
        knn_options = {} if knn_options is None else knn_options
        return KNN(c, c, k=k, **knn_options)

    @cascade(reduce="concat")
    def lengths(self) -> ndarray:
        """
        Returns the lengths of the cells of the subtree, one row per cell in tree
        order, `NaN` for the cells that are not 1d.
        """
        return _lengths_of_block(self)

    @cascade(reduce="sum")
    def length(self) -> float:
        """Returns the total length of the 1d cells of the subtree."""
        return _lengths_of_block(self)

    @cascade(reduce="concat")
    def areas(self) -> ndarray:
        """
        Returns the surface areas of the cells of the subtree, one row per cell in
        tree order, `NaN` for the cells that are not 2d. The cross-sectional area
        of 1d cells is their field `A`.
        """
        return _areas_of_block(self)

    @cascade(reduce="sum")
    def area(self) -> float:
        """Returns the total surface area of the 2d cells of the subtree."""
        return _areas_of_block(self)

    @cascade(reduce="concat")
    def volumes(self) -> ndarray:
        """
        Returns the volumes of the cells of the subtree, one row per cell in tree
        order. 2d cells need their thickness `t`, 1d cells their cross-sectional
        area `A`.
        """
        return self.celldata.volumes()

    @cascade(reduce="concat")
    def _weight_volumes_(self) -> ndarray:
        return self.celldata._weight_volumes_()

    @cascade(reduce="sum")
    def volume(self) -> float:
        """Returns the total volume of the cells of the subtree."""
        return self.celldata.volumes()

    def index_of_closest_point(self, target: Iterable) -> int:
        """Returns the index of the closest point to a target."""
        return index_of_closest_point(self.coords(), np.array(target, dtype=float))

    def index_of_furthest_point(self, target: Iterable) -> int:
        """
        Returns the index of the furthest point to a target.
        """
        return index_of_furthest_point(self.coords(), np.array(target, dtype=float))

    def index_of_closest_cell(self, target: Iterable) -> int:
        """Returns the index of the closest cell to a target."""
        return index_of_closest_point(self.centers(), np.array(target, dtype=float))

    def index_of_furthest_cell(self, target: Iterable) -> int:
        """
        Returns the index of the furthest cell to a target.
        """
        return index_of_furthest_point(self.centers(), np.array(target, dtype=float))

    def nodal_distribution_factors(
        self, weights: str | ndarray = "volume"
    ) -> ndarray | csr_matrix:
        """
        Retruns nodal distribution factors for all nodes of all cells
        as a 2d array. The returned array has the same shape as the
        topology array, where the j-th factor of the i-th row is the
        contribution of element i to the j-th node of the cell.

        Parameters
        ----------
        weights: Union[str, numpy.ndarray], Optional
            The metric which is used to calculate the factors. Valid
            strings are 'volume' and 'uniform'. If it is an array, it
            must be an 1d array with a length matching the number of
            cells. Default is 'volume'.

        Returns
        -------
        numpy.ndarray or sigmaepsilon.math.linalg.sparse.csr.csr_matrix
            An array with the same shape as the topology.

        Note
        ----
        For a given node, the sum of all contribution factors from all
        the cells that meet at that node is one.

        See also
        --------
        :func:`~sigmaepsilon.mesh.utils.utils.nodal_distribution_factors`
        """
        assert self.is_source(), "This can only be called on objects with PointData."
        topo = self._local_topology_()

        if isinstance(topo, TopologyArray):
            if topo.is_jagged():
                topo = topo.to_csr()
            else:
                topo = topo.to_numpy()

        if isinstance(weights, str):
            if weights == "volume":
                weights = self._weight_volumes_()
            elif weights == "uniform":
                weights = np.ones(topo.shape[0], dtype=float)

        assert isinstance(weights, ndarray), "'weights' must be a NumPy array!"
        assert len(weights) == topo.shape[0], (
            "Mismatch in shape. The weights must have the same number of "
            + "values as cells in the block."
        )

        return nodal_distribution_factors(topo, weights)

    def _rotate_attached_cells_(self, *args, **kwargs):
        for block in self.cellblocks(inclusive=True):
            block.celldata._rotate_frames_(*args, **kwargs)

    def _in_all_pointdata_(self, key: str) -> bool:
        blocks = self.pointblocks(inclusive=True)
        return all(list(map(lambda b: key in b.pointdata.fields, blocks)))

    def _in_all_celldata_(self, key: str) -> bool:
        blocks = self.cellblocks(inclusive=True)
        return all(list(map(lambda b: key in b.celldata.fields, blocks)))

    def _detach_block_data_(self, data: str | ndarray | NoneType = None) -> Iterator:
        blocks = self.cellblocks(inclusive=True, deep=True)
        for block in blocks:
            source = block.source()
            coords = source.coords()
            topo = block.celldata.connectivity

            point_data = None
            if isinstance(data, ndarray):
                if not data.shape[0] == len(source.pointdata):
                    raise ValueError(
                        "The length of scalars must match the number of points."
                    )
                point_data = data
            elif isinstance(data, str):
                if data in source.pointdata.fields:
                    point_data = np.asarray(source.pointdata._export_read(data))
            else:
                if data is not None:
                    if not isinstance(data, str):
                        raise TypeError("Data must be a NumPy array or a string.")

            if point_data is not None:
                c, d, t = detach_mesh_data_bulk(coords, topo, point_data)
                yield block, c, t, d
            else:
                c, t = detach_mesh_bulk(coords, topo)
                if data is not None:
                    if data in block.celldata.fields:
                        d = np.asarray(block.celldata._export_read(data))
                        if len(d.shape) == 2:
                            c, t, d = explode_mesh_data_bulk(c, t, d)
                        else:
                            assert len(d.shape) == 1, "Cell data must be 1d or 2d."
                        yield block, c, t, d
                    else:
                        yield block, c, t, None
                else:
                    yield block, c, t, None

    def _has_plot_scalars_(self, scalars: str | ndarray | NoneType) -> list:
        """
        Returns a boolean value for every cell block in the mesh. A value
        for a block is True, if data is provided for plotting. If 'scalars'
        is a NumPy array, it is assumed that the mesh is centralized an therefore
        all values are True. Otherwise the data key must be a sting and if data is found
        in a blocks database or in the database of the related source, the value is True.
        """
        res = []
        for block in self.cellblocks(inclusive=True, deep=True):
            if isinstance(scalars, ndarray):
                res.append(True)
            elif isinstance(scalars, str):
                if block.source(scalars) is not None:
                    res.append(True)
                elif scalars in block.celldata.fields:
                    res.append(True)
                else:
                    res.append(False)
            elif scalars is None:
                res.append(False)
            else:
                raise ValueError("'scalars' must be a string or a NumPy array")
        return res

    if __hasvtk__:
        import vtk

        def to_vtk(
            self, multiblock: bool = False
        ) -> vtk.vtkUnstructuredGrid | vtk.vtkMultiBlockDataSet:
            """
            Returns the cells of the subtree as a `VTK` object, for other programs:
            one grid with the points the cells use, the cells in tree order and the
            fields every block has. See :func:`~sigmaepsilon.mesh.io.to_vtk.to_vtk`.

            .. versionchanged:: 4.0.0
                One grid of the subtree instead of a list of grids of its blocks;
                the `deepcopy` keyword is removed.

            Parameters
            ----------
            multiblock: bool, Optional
                If True, a `vtkMultiBlockDataSet` with a grid for each cell block.
                Default is False.

            Returns
            -------
            vtk.vtkUnstructuredGrid or vtk.vtkMultiBlockDataSet
            """
            exporter: Callable = exporters["vtk"]
            return exporter(self, multiblock=multiblock)

    if __hasvtk__ and __haspyvista__:
        import vtk
        import pyvista as pv

        def to_pv(
            self,
            multiblock: bool = False,
            scalars: str | ndarray | NoneType = None,
        ) -> pv.UnstructuredGrid | pv.MultiBlock:
            """
            Returns the cells of the subtree as a `PyVista` object, see
            :func:`~sigmaepsilon.mesh.io.to_pyvista.to_pv`.

            .. versionchanged:: 4.0.0
                One grid of the subtree instead of a list of grids of its blocks;
                the `deepcopy` keyword is removed.

            Parameters
            ----------
            multiblock: bool, Optional
                If True, a `pyvista.MultiBlock` with a grid for each cell block.
                Default is False.
            scalars: str or numpy.ndarray, Optional
                The name of a field to make the active scalars, or values for each
                point of the mesh or each cell of the subtree. Default is None.

            Returns
            -------
            pyvista.UnstructuredGrid or pyvista.MultiBlock
            """
            exporter: Callable = exporters["PyVista"]
            return exporter(self, multiblock=multiblock, scalars=scalars)

    if __haspyvista__:
        import pyvista as pv

        def pvplot(self, *args, **kwargs) -> NoneType | pv.Plotter | ndarray:
            """
            Convenience function for plotting the mesh using PyVista. All arguments are
            forwarded to :func:~`sigmaepsilon.mesh.plotting.pvplot.pvplot`, refer the
            documentation of this function for the details.

            .. note::
                See https://github.com/pyvista/pyvista for more examples with
                ``pyvista``. Be sure to install ``pyvista`` with ``pip install
                pyvista`` if you wish to use it.

            Returns
            -------
            Union[None, pv.Plotter, numpy.ndarray]
                A PyVista plotter if `return_plotter` is `True`, a NumPy array if
                `return_img` is `True`, or nothing.

            See Also
            --------
            :func:`to_pv`
            :func:`to_vtk`
            """
            plotter: Callable = plotters["PyVista"]
            return plotter(self, *args, **kwargs)

    def plot(
        self,
        *,
        backend: str | NoneType = None,
        style: str = "default",
        skip_unsupported: bool = False,
        notebook: bool = False,
        **kwargs,
    ) -> Any:
        """
        Plots the mesh, every block with its style resolved for the backend.

        One plot uses one backend for the whole mesh. A backend named explicitly is
        used as is. Without a name, PyVista is used; if PyVista isn't installed,
        matplotlib is used with a warning if it can draw every block, otherwise it
        raises an ``ImportError``. The backend is never stored on a block.

        Parameters
        ----------
        backend: str, Optional
            ``"pyvista"`` or ``"matplotlib"``, or another registered backend.
            Default is None.
        style: str, Optional
            The name of a named style of the blocks (`config.named_styles`). Default
            is ``"default"``, the style of the blocks (`config.style`).
        skip_unsupported: bool, Optional
            If ``True``, the blocks that the backend can't draw (3d cells with
            matplotlib) are left out; otherwise they raise a ``ValueError``.
            Default is ``False``.
        notebook: bool, Optional
            Whether to plot in an IPython notebook enviroment, for PyVista.
            Default is False.
        **kwargs: dict, Optional
            Keyword arguments for the plotting function of the backend:
            :func:`~sigmaepsilon.mesh.plotting.pvplot` or
            :func:`~sigmaepsilon.mesh.plotting.mplplot`. Those that the function
            doesn't take go to the backend for every block, after the style.

        Example
        -------
        >>> from sigmaepsilon.mesh import PolyData, PointData
        >>> from sigmaepsilon.mesh.cells import Q4
        >>> from sigmaepsilon.mesh.grid import grid
        >>> coords, topo = grid(size=(2, 1), shape=(4, 2), eshape="Q4")
        >>> mesh = PolyData(PointData(x=coords), Q4(topology=topo))
        >>> ax = mesh.plot(backend="matplotlib")

        See Also
        --------
        :func:`~sigmaepsilon.mesh.plotting.pvplot`
        :func:`~sigmaepsilon.mesh.plotting.mplplot`
        """
        # pylint: disable=import-outside-toplevel  # `plotting` imports `data`
        from ..plotting.registry import choose_backend

        chosen = choose_backend(self, backend)
        if chosen.name == "pyvista":
            kwargs["notebook"] = notebook
        return chosen.plot(
            self, style=style, skip_unsupported=skip_unsupported, **kwargs
        )

    def __after_join_parent__(
        self, parent: DeepDict, key: Hashable | NoneType = None
    ) -> NoneType:
        super().__after_join_parent__(parent, key)
        # the cells without points of their own refer to the points of the source;
        # the ids need nothing, they are computed from the place of the block
        source = self.source()
        for cb in self.cellblocks(inclusive=True):
            if cb.celldata.pointdata is None:
                cb.celldata.pointdata = source.pointdata

    def __repr__(self):
        return "PolyData(%s)" % (dict.__repr__(self))


containers.register(PolyData)


def _check_block(key: Any, value: Any) -> None:
    if isinstance(value, PolyData):
        return
    if key == "frame" and isinstance(value, FrameLike):
        raise TypeError(
            "`frame` is not a keyword of PolyData, the items of a PolyData are "
            "blocks only. Give the frame to the points, e.g. "
            "`PointData(x=coords, frame=frame)`"
        )
    raise TypeError(
        f"The item {key!r} of a PolyData is a {type(value).__name__}, not a "
        "PolyData: the items of a PolyData are blocks only. Keep data of your own "
        "in `block.config.attrs` (e.g. `block.config.attrs.material = 'steel'`), "
        "data of other tools in `block.config.meta`, and values per point or cell "
        "in `pointdata.data` or `celldata.data`"
    )


def _missing_block_message(block: PolyData, key: Hashable) -> str:
    message = f"No block {key!r} in {_block_name(block)}"
    names = [k for k in dict.keys(block) if isinstance(k, str)]
    if isinstance(key, str):
        close = get_close_matches(key, names, n=3)
        if close:
            message += f" (did you mean {' or '.join(map(repr, close))}?)"
    return (
        message + ". Create nested blocks with a tuple key, e.g. "
        "`mesh['A', 'Part1'] = PolyData(...)`"
    )


def _block_name(block: PolyData) -> str:
    address = block.address
    return str(list(address)) if address else "the root"


def _spec_key(spec: Any) -> tuple:
    return (spec.kind, spec.location, spec.dtype, spec.shape)


def _filled_rows(
    cells: CellData, spec: Any, row: tuple, fill_value: Any, name: str
) -> ndarray:
    """The rows of the cells of a block without the field `name`."""
    dtype = np.dtype(spec.dtype) if spec.dtype is not None else np.dtype(float)
    if fill_value is None:
        fill_value = spec.default
    if fill_value is None:
        if dtype.kind not in "fc":
            raise ValueError(
                f"the cell field {name!r} has dtype {dtype}: give a 'fill_value'"
            )
        fill_value = np.nan
    if not np.can_cast(np.asarray(fill_value).dtype, dtype, casting="same_kind"):
        raise ValueError(
            f"the fill value {fill_value!r} doesn't cast to the dtype {dtype} of "
            f"the cell field {name!r}"
        )
    if spec.location == "node":
        row = (cells.Geometry.number_of_nodes,) + tuple(row[1:])
    return np.full((len(cells),) + tuple(row), fill_value, dtype=dtype)


def _lengths_of_block(block: PolyData) -> ndarray:
    cells = block.celldata
    if cells.Geometry.number_of_spatial_dimensions == 1:
        return cells.lengths()
    return np.full(len(cells), np.nan)


def _areas_of_block(block: PolyData) -> ndarray:
    cells = block.celldata
    if cells.Geometry.number_of_spatial_dimensions == 2:
        return cells.areas()
    return np.full(len(cells), np.nan)
