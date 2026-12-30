# Changelog

All notable changes to this project will be documented in this file. If you are interested in bug fixes, enhancements etc., best follow the project on GitHub.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `sigmaepsilon.mesh.data.Attrs`, `Style`, `BlockConfig` and `Cascade`: the pydantic models of the configuration of a block in 4.0, which holds its attributes (`attrs`), its style (`style`, `backend_styles`, `named_styles`) and the metadata of other tools (`meta`). The models validate values when they are set and keep only the values set on the block (`local_values()`, `is_set()`, `unset()`). `PolyData.config_class` names the model of a block class.
- `sigmaepsilon.mesh.plotting.registry`: the registries of plotting backends (`pyvista`, `matplotlib`), renderers and presets. Renderers and presets are registered per backend for a cell type, by its label, or for the cells of a topological dimension, and the most specific one wins: the label, the labels of its bases, the dimension (per property for presets). Presets are settings of the session, changed in place with `presets(backend, dim=1).line_width = 0.8`. Packages register theirs in a module named by an entry point of the group `sigmaepsilon.mesh.renderers`. `Renderer`, `register_backend`, `register_renderer`, `register_preset` and `presets` are exported from `sigmaepsilon.mesh.plotting`.

- `PolyData.resolved_attrs()` and `PolyData.resolved_style(backend=None, name="default")`: the attributes and the style of a block with what the blocks above it set. A style property is looked up in the named style, then on the block (the override for the backend, then the neutral style), then on each block above it, then in the preset of the backend for the cells, then in the default; the backend options are merged per option.
- `sigmaepsilon.mesh.plotting.registry.default_backend()`: PyVista, or matplotlib if PyVista isn't installed.
- Renderers for PyVista (1d, 2d and 3d cells) and matplotlib (1d and 2d cells, on 2d or 3d axes), and `sigmaepsilon.mesh.plotting.mplplot`, which plots a mesh with matplotlib and returns the axes. The matplotlib renderers draw cells of any order along their outline, translate the style (`color`, `opacity`, `cmap`, `line_width`, `show_edges`, `edge_color`, `edge_width`, the backend options) and colour the cells by a user field of the cells (`scalars="name"`).
- `PolyData.plot(backend=None, style="default", skip_unsupported=False, **kwargs)` chooses the backend: the one named, or PyVista; without PyVista, matplotlib with a warning if it can draw every block, otherwise an `ImportError`. A backend that can't draw some blocks raises a `ValueError` naming them, unless `skip_unsupported=True`. `choose_backend`, `blocks_to_draw` and `unsupported_blocks` of `sigmaepsilon.mesh.plotting.registry` implement these rules, and a backend has a driver, the function that plots with it.

- `PolyData.save(path)` and `PolyData.load(path)`: a mesh saved in a file keeps everything, the tree of blocks and their classes, the configuration of every block (the values set on it), the fields with their specs, and the frames in the form they are stored in. The suffix of the file name chooses the format, and there is no default: `.npz` (NumPy, needs nothing else) or `.h5` / `.hdf5` (HDF5, chunked and compressed, needs `h5py`: `pip install sigmaepsilon.mesh[hdf5]`, a new extra). `load` checks the format marker of the file first. Fields whose spec says `persist=False` aren't saved. Formats are registered by suffix in `sigmaepsilon.mesh.io.backends`.
- `PolyData.to_dict()` and `PolyData.from_dict(d)`: the format-neutral description of a mesh, JSON values and the arrays they refer to, which the formats are built on (`sigmaepsilon.mesh.io.description`).
- A loaded mesh has the classes it was saved with, if the class of the root is the class `load` is called on or a subclass of it (otherwise a `TypeError`), block by block and cell block by cell block. A label that isn't registered imports the modules named by the entry points of the group `sigmaepsilon.mesh.classes`, then falls back along the labels of the bases with a warning, and the labels are saved again unchanged. `resolve="base"` uses the classes of `sigmaepsilon.mesh` only. `sigmaepsilon.mesh.data.registry.label_chain` gives the labels of a class and its bases.
- Versions and migrations (`sigmaepsilon.mesh.io.migrations`): the core fields are saved with the schema version of the package that owns them. Fields of an older version are migrated in memory on load by the migrations the package registers with `@sigmaepsilon.mesh.io.migration(package, from_version, to_version)`, which work on the stored representation of a block (`StoredBlock`); `migrate=False` raises instead. Fields of a newer version, or of a package that isn't installed, are kept as they are and saved again unchanged, with a warning (`on_newer="error"`, `on_missing="error"` raise). `sigmaepsilon.mesh.io.upgrade(path)` rewrites a file with the installed versions.

### Changed

- **Breaking:** `PolyData.config` is the block configuration, an instance of `config_class`, instead of a `DeepDict` of plotting settings. It holds only what is set on the block; a value set on a block reaches the blocks below it, property by property. It is copied and pickled with the block, and the configuration of a pickle of 3.x is dropped on load. See the migration guide.
- **Breaking:** `pvplot` and `PolyData.plot` draw every block with its resolved style. `style` names a named style of the blocks instead of the representation of PyVista, which is a backend option (`config.style.backend_options["pyvista"] = {"style": "wireframe"}`); `show_edges` defaults to `None`, which leaves it to the style. The keywords of the call apply to every block, after the style.
- **Breaking:** a 2d cell without a thickness `t` and a 1d cell without a cross-sectional area `A` raise a `ValueError` in `thickness()`, `areas()` and `volumes()` instead of counting as 1.0. The input falls back to the attribute of the same name of the configuration of the block, or of the nearest block above it that sets it (`mesh.config.attrs.t = 0.01`).
- **Breaking:** the items of a `PolyData` are blocks only. Any other item, set with `mesh[key] = value` or given as a keyword of the constructor (`frame=` among them), raises a `TypeError` that names `block.config.attrs` and `block.config.meta` as the places for other data. A pickle of 3.x is loaded without the items that are not blocks, with a `UserWarning`.
- **Breaking:** reading a missing key of a `PolyData` raises a `KeyError` that names close matches, also on a locked mesh (which raised a `DeepDictLockedError`), instead of creating an empty block. Create nested blocks with a tuple key, `mesh["A", "Part1"] = PolyData(...)`.
- **Breaking:** `LineData.plot()` plots with PyVista by default instead of Plotly, without a warning. An unknown backend raises a `ValueError` instead of a `NotImplementedError`.
- **Breaking:** `PolyData.to_vtk()`, `PolyData.to_pv()`, `sigmaepsilon.mesh.to_vtk` and `sigmaepsilon.mesh.to_pv` return one grid of the subtree instead of a list of grids of its cell blocks: the points the cells use, in the frame of the root, the cells in tree order with their VTK cell types, and the user fields every block has with the same spec (of the cells, one value per cell; of the points). `multiblock=True` gives a grid per cell block, named by its path. `scalars` names a field to make active, or gives a value for each point of the mesh or each cell of the subtree. The `deepcopy` keyword is removed, the arrays are always copied.
- **Breaking:** a cell type or container class with the label of another class raises `ValueError` instead of a `FutureWarning`, and is not created.
- The minimum version of pydantic is 2.5.

### Removed

- `PolyData._init_config_`, `PolyData._get_config_`, `PolyData._pv_config_key_`, `PolyData._k3d_config_key_` and `LineData._init_config_`. The defaults of `LineData` for PyVista (black lines, 10 pixels wide, drawn as tubes) are a preset for 1d cells.
- The `config_key` keyword of `pvplot` and `PolyData.plot`.
- The support of K3D and Plotly, deprecated in 3.8: `PolyData.k3dplot`, `PolyData.to_k3d`, `sigmaepsilon.mesh.to_k3d`, `sigmaepsilon.mesh.io.to_k3d`, `sigmaepsilon.mesh.plotting.k3dplot`, the module `sigmaepsilon.mesh.plotting.plotly` with `plot_lines_plotly`, `scatter_lines_plotly`, `scatter_points_plotly` and `triplot_plotly`, `LineData.__plot_plotly__`, the backends `"k3d"` and `"plotly"` of `plot` (which raise a `ValueError`), and the flags `__hask3d__` and `__hasplotly__` of `sigmaepsilon.mesh.config`. K3D, Plotly and `sphinx-plotly-directive` are no longer in the dependency groups. The plotting notebook shows PyVista and Matplotlib.
- The names deprecated in 3.6, which raise `AttributeError` or `ImportError`: the classes `PolyCell`, `PolyCellGeometry`, `PolyCellGeometry1d`, `PolyCellGeometry2d` and `PolyCellGeometry3d`, the protocols `PolyCellProtocol` and `GeometryProtocol`, the type variables `PointDataLike`, `CellDataLike`, `PolyCellLike`, `PolyDataLike` and `MeshDataLike`, the metaclasses `ABCMeta_AkWrapper` and `ABCMeta_PolyCell` and the classes `ABC_AkWrapper` and `ABC_PolyCell`, and the modules `sigmaepsilon.mesh.data.polycell`, `sigmaepsilon.mesh.typing.abcakwrapper` and `sigmaepsilon.mesh.typing.abcpolycell`.
- The keywords `pd` and `cd` of `PolyData`, `coords` of `PointData`, `topo`, `areas` and `pd` of the cell types, and `wrap` and `db` of the data classes. They raise `TypeError` naming the new keyword, instead of ending up among the items or the user fields.
- The properties `PolyData.pd`, `PolyData.cd`, `CellData.pd`, `CellData.db`, `PointData.db`, `CellData.nodes` and `CellData.has_nodes`, the `_dbkey_*` class attributes and `_wrapped`. A subclass of `PolyData` that sets `_point_class_` or `_point_array_class_` raises `TypeError`.
- `AkWrapper` (`sigmaepsilon.mesh.data.akwrapper`) and the compatibility layer of the storage of 3.6 (`sigmaepsilon.mesh.data.compat` with `LegacyArray`, `LegacyRecord` and `GuardedUserFields`). Reading a user field as an attribute, the attributes of the Awkward record and setting an attribute that isn't declared raise `AttributeError`; a field is read by its name only (`pd["__x"]` raises `KeyError`, `pd[0]` raises `TypeError`), `to_numpy()` is no longer a method of the values, and ragged user fields raise `ValueError`. The internal names of 3.6 are plain names of user fields, and `from_parquet` no longer reads the files of 3.6.
- `_attr_map_` and `data_class` (`sigmaepsilon.mesh.data._twolayer`): a class that sets one of them raises `TypeError`. Declare the fields in a nested `Schema`, and derive a cell type from the class of its data.
- Setting the ids: `pd.id` and `cd.id` are read-only, and the `id` and `i` keywords of the constructors raise `TypeError`. Writing them as a core field with `core.set("id", ...)` raises `AttributeError`. Setting `cd.frames` after construction raises `AttributeError`.
- `PolyData.rotate`, `PolyData.spin`, `CellData._rotate_`, `PolyData.pim`, `PolyData.cim`, `PolyData.cell_ids()` and `PolyData.cell_indices()`.
- The `FutureWarning` of a cell field with one value of shape `(nNE, ...)` per cell in `pull`: it is pulled as one value per cell.

## [3.8.1] - 2026-12-29

### Fixed

- The areas of 2d cells other than `T3` are measured in the frames of the cells, instead of on the x-y plane. A cell that wasn't parallel to the x-y plane got a wrong area, zero or negative for a cell perpendicular to it, and so did its volume and the weights of `pull` and `nodal_distribution_factors`.

## [3.8.0]

### Added

- `sigmaepsilon.mesh.data.frames.FrameStorage`: the frames of a cell block are stored in one of three forms, one frame for all cells, one frame per cell, or a few frames and an index per cell, and are not expanded to one set of axes per cell. A block created without frames shares one frame with its points (72 bytes instead of 72 bytes per cell).
- `frame_index` of the cell constructors: the index of the frame of every cell in `frames`, e.g. `L2(topology=..., frames=axes3, frame_index=orientation)` for 10⁵ beams with 3 orientations.
- `points_of_cells` takes `frame_index`, and a single frame is no longer expanded to the cells. The local coordinates, the Jacobians, the areas of triangles and the normals of the cells read the stored form of the frames.
- `CellData._default_frames_()`: the frames of cells created without them; a cell type with frames of its own overrides it.
- `PolyData.id`: the global ids of the cells of a subtree, also on a block without cells of its own.
- `PolyData.celltypes()`, `PolyData.lengths()`, `PolyData.length()` and `PolyData.cell_field(name, missing="raise", fill_value=None)`, which reads a field of the cells of a subtree and can fill the rows of the blocks without it.
- `sigmaepsilon.mesh.data.cascade.cascade`: a decorator that makes a method written for one cell block cascade over the subtree, with the filters of `cellblocks()` (`blocktype`, `deep`) and caching while the mesh is locked. The cell methods of `PolyData` use it.

### Changed

- `cd.frames` returns a read-only array, a view of the stored frames where it can be. Writing into it raises `ValueError`; write to a copy.
- `PointData` keeps a copy of the frame it is given, and `pd.frame` returns a new frame object, so orienting either no longer moves the points.
- The global ids of points and cells are computed from the place of their block in the mesh, in tree order, and cached while the mesh is locked. Adding, moving or removing a block no longer rewrites the arrays of the blocks, and a block outside of a mesh has no ids. Ids stored by the files and pickles of earlier versions are dropped on load. `list(cd.core)` no longer lists `id`.
- The cell methods of `PolyData` walk the subtree in one order and return one row per cell: `areas()` gives `NaN` for the cells that are not 2d, instead of leaving out the 3d blocks and giving the cross-sectional areas of 1d cells, and `area()`, `length()` and `volume()` ignore the `NaN` rows. `cells_coords()` returns a `JaggedArray` over blocks with different cell types, and `centers()` and `cells_coords()` work over several point clouds.
- `PolyData.topology()` returns global point ids, which index `mesh.root.coords()`: the ids of the points of a block add the number of points of the blocks before it. For a mesh with one point cloud they are the same as before. It takes only `return_inds` and the filters `blocktype` and `deep`.
- While a mesh is locked, writing a field of its points or cells drops the cached ids and results.

### Deprecated

- Setting `cd.frames` after construction: the frames are fixed from 4.0 on. Give them to the constructor.
- `PolyData.rotate`, `PolyData.spin` and `CellData._rotate_`: they turn the points and the frames of the cells, but no data given in them. Rotate the coordinates before building the mesh, e.g. with `PointCloud.rotate`.
- Setting `pd.id` or `cd.id`, also with the `i` and `id` keywords of the constructors: the ids are computed from 4.0 on. Until then the ids set are returned. Keep a numbering of your own in a user field.
- `PolyData.pim` and `PolyData.cim`, use `pointdata.id` and `id`; `PolyData.cell_ids()`, use `PolyData.id`.
- A 2d cell without a thickness `t` or a 1d cell without a cross-sectional area `A` counts as 1.0 in a volume with a `FutureWarning`; from 4.0 on it raises `ValueError`. The default weights of `pull` and `nodal_distribution_factors` use the length or the area of these cells, without a warning.
- Reading a missing key of an unlocked mesh creates a block with a `FutureWarning`; from 4.0 on it raises `KeyError`. Create nested blocks with a tuple key, `mesh["A", "Part1"] = PolyData(...)`.
- An item of a `PolyData` that is not a block, also as a keyword of the constructor, is stored with a `FutureWarning`; from 4.0 on it raises `TypeError`. `PolyData(..., frame=frame)` stored the frame as an item named `'frame'` and never set a frame: give it to the points, `PointData(x=coords, frame=frame)`.
- The support of K3D and Plotly: `PolyData.k3dplot`, `PolyData.to_k3d`, `PolyData.plot(backend="k3d")`, `sigmaepsilon.mesh.io.to_k3d`, `sigmaepsilon.mesh.plotting.k3dplot`, the Plotly functions of `sigmaepsilon.mesh.plotting` and `LineData.plot(backend="plotly")`. Plot with PyVista or Matplotlib. `LineData.plot()` without a backend warns with a `FutureWarning`, its default becomes PyVista in 4.0.

### Fixed

- `PolyData.surface` and `CellData.extract_surface(detach=False)` gave degenerate triangles for points with a rotated frame, as the extrusions of `TriMesh` have: the points of the surface were matched in the wrong frame.
- `PolyData.to_standard_form` filled the frames of blocks without them with NaN; they get the frames their cell type computes.

## [3.7.0]

### Added

- `sigmaepsilon.mesh.data.fields`: `FieldSpec`, the spec of a field (kind, location, master coordinates of the sample points, dtype, component shape), with a JSON round trip, the inference of a spec from a first value and the validation of values against a spec, including uniform values. The data classes use it from 3.7 on.
- `FieldStore`, the storage of the fields of point and cell data, with the views `CoreFields` and `UserFields` and their common access API `Fields`: reads return arrays that share memory with the storage, uniform values are expanded on read as read-only views, and every write is validated against the spec of the field.
- `sigmaepsilon.mesh.data.schema`: a data class declares its core fields in a nested `Schema`, which `DataMeta` merges with the schemas of the bases and replaces with a subclass of `Schema` (`fields()`, `spec()`, `owner()`, `to_json()`). Reusing the name of an inherited field, combining two fields with the same name or hiding an attribute of the class raises `TypeError`. Each field records its owner, the class and the package that declares it, with the schema version of the package (`__schema_version__`, 1 for `sigmaepsilon.mesh`). Every declared field gets a property.
- `PointData` and `CellData` store their fields in a `FieldStore`: the core fields of their `Schema` (`x`, `activity` and `id` of points; `connectivity`, `activity`, `id` and `ndf` of cells; `A` of 1d cells; `t` of 2d cells) through `core` and their properties, and the user fields through `data`, a mutable mapping with no naming rules. `pd["name"]` is a shortcut for `pd.data["name"]`. The constructors take the core fields by name, and a single value stands in for every item.
- `CellData.connectivity` and `CellData.has_connectivity`.
- The parts that the declared spec of a core field leaves open, its dtype or the shape of its values, follow the values: a write that doesn't fit the earlier ones fixes them again, while what the `Schema` declares is checked on every write. The primary field keeps its spec.
- `del cd.core[name]` clears a core field: its value and the spec fixed by its first write go, so the next write can give it another shape. The field stays declared; the primary field (`x`, `connectivity`) can't be cleared.
- `CellData.to_master(x, frame=None)`: the cells that contain some points and the master coordinates of the points within them, for every cell type, curved and higher order cells included, and for lines and surfaces in 3d. The helpers are in `sigmaepsilon.mesh.utils.master`.
- The class docstring of every cell type describes its master cell: the domain and the order of the nodes.

### Changed

- Requires `sigmaepsilon.core` 1.4.1, which no longer hides `FutureWarning` on import: the warnings of 3.7 about the changes of 4.0 are shown.
- Fields are NumPy arrays, validated on every write. Reads by name return NumPy arrays, which still have a `to_numpy` method until 4.0.
- Writing the internal name of a core field (`cd["_id"] = ...`) raises `ValueError` instead of overwriting the field, and a user field can have the name of a core field. Until 4.0, `data` rejects the internal names of the attribute maps (`pd.data["__x"] = ...`), which the files of 3.6 still use.
- `fields` and the exports (`to_dict`, `to_list`, `to_ak`, `to_dataframe`, `to_parquet`, and the ones of `PolyData`) have one column per field, under the plain names of the fields (`x`, `connectivity`, `frames`, `id`, ...) instead of the internal names of 3.6 (`__x`, `_topology`, ...). This is not announced by a warning; see the migration guide. A user field with the name of a core field is exported as `data.<name>`, and `from_parquet` reads the files of both versions.
- `to_ak` builds the Awkward array from the arrays of the fields instead of going through Python lists, and keeps their regular dimensions: 0.3 ms instead of 2.7 s for 216 000 H8 cells.
- When the blocks of a mesh are merged, a block without `activity` counts as active.
- `PointData.pull` and `CellData.pull` read the location of a field from its spec: a field with location `"cell"` has the same value at every node of a cell, a field with location `"node"` one value per node. Cell blocks without the field are left out of `PointData.pull` instead of raising `KeyError`, and the default weights are normalized over the blocks that have it. Fields with components keep their component axes. Fields with location `"master"` raise `NotImplementedError`.

### Deprecated

- `_attr_map_` on data classes, in favour of a nested `Schema`. A class of another package that declares it warns; it is removed in 4.0.
- `CellData.nodes` and `CellData.has_nodes`, use `connectivity` and `has_connectivity`; the `areas` keyword of the cells, use `A`.
- The storage API of 3.6: `_wrapped`, `db`, the `_dbkey_*` class attributes, reads by internal name (`pd["__x"]`) and selecting exported fields by one (`to_dataframe(fields=["_topology"])`), `to_numpy()` on field values and positional indexing of data classes (`DeprecationWarning`); reading user fields as attributes, the attributes of the Awkward record, setting attributes that store no data, and ragged user fields (`FutureWarning`). All of them are removed in 4.0.
- Pulling a field with location `"cell"` and values of shape `(nE, nNE, ...)` to the points takes them as values at the nodes, as in 3.6, with a `FutureWarning`; from 4.0 it is pulled as one value per cell. Store values at the nodes with `location="node"`.
- `AkWrapper`, the base class of the data classes, has no storage of its own anymore; creating one warns.

### Fixed

- `L3` cells are written to and read from VTK, PyVista and meshio with their nodes in the order of VTK, which puts the midpoint last. Before, a straight cell of length 2 had a length of 3 in PyVista (#189). A cell type whose order of the nodes isn't the one of VTK declares it in `Geometry.vtk_node_order`; the helpers are in `sigmaepsilon.mesh.utils.topology.nodeorder`.

## [3.6.1]

### Added

- `PolyData.read`, `PolyData.from_pv` and `PolyData.from_meshio` take `celltypes`, the classes to use for the cells by VTK id or meshio type name.

### Fixed

- A subclass of a cell type with the same VTK id, such as an element of `sigmaepsilon.solid.fem`, changed the class of the cells read through VTK, PyVista or meshio (#183). Files are read as the cell types of `sigmaepsilon.mesh` again.
- Six notebooks of the documentation failed when they were run: `compound2`, `compound3`, `plotting`, `joint_cube`, `mesh_analysis` and `voxelize_stand` (#184). All notebooks of the documentation run on CI now.

## [3.6.0]

### Added

- Cell types and container classes are registered by their `label` (`sigmaepsilon.mesh.data.registry`). Their `base_label` is the label of the nearest base class that has one. `L2`, `L3`, `PolyData`, `LineData` and `TriMesh` have a label now.
- The type variables `PointDataT`, `CellDataT` and `PolyDataT` in `sigmaepsilon.mesh.typing`.
- The classes `CellData1d`, `CellData2d` and `CellData3d` in `sigmaepsilon.mesh.data`, the bases of the cell types by dimension. A cell type whose geometry has a different dimension raises a `TypeError`.
- `PointData.pointcloud()` and the class attributes `PolyData.pointdata_class` and `PointData.pointcloud_class`.
- A page about migrating to 4.0 in the documentation.

### Changed

- `PolyCell` is merged into `CellData`: a cell type is a subclass of `CellData` and holds its data itself. The code that used `cd.db` still works, with a `DeprecationWarning`.
- `CellDataProtocol` describes the cell types too. It takes over the members of `PolyCellProtocol`.
- A cell type or container class with the label of another class issues a `FutureWarning` and is not registered. This is an error from 4.0 on.

### Deprecated

These names work until 4.0, see the page about migrating to 4.0 in the documentation.

- The classes `PolyCell` (use `CellData`) and `PolyCellGeometry`, `PolyCellGeometry1d`, `PolyCellGeometry2d`, `PolyCellGeometry3d` (`CellGeometry`, `CellGeometry1d`, `CellGeometry2d`, `CellGeometry3d`), and the protocols `PolyCellProtocol` (`CellDataProtocol`) and `GeometryProtocol` (`CellGeometryProtocol`).
- The attribute `db` of the cells, which returns the cells themselves, and the class attribute `data_class` of cell types.
- The keywords `pd` and `cd` of `PolyData` (use `pointdata` and `celldata`), `coords` of `PointData` (`x`), and `topo` and `pd` of the cell types (`topology`, `pointdata`).
- The properties `pd` and `cd` of `PolyData` (use `pointdata` and `celldata`) and `pd` of the cells (`pointdata`).
- The class attributes `PolyData._point_class_` (use `PolyData.pointdata_class`) and `PolyData._point_array_class_` (`PointData.pointcloud_class`).
- The type variables `PointDataLike` (use `PointDataT`), `CellDataLike` and `PolyCellLike` (`CellDataT`), `PolyDataLike` and `MeshDataLike` (`PolyDataT`).
- The metaclasses `ABCMeta_AkWrapper` and `ABCMeta_PolyCell` (use `sigmaepsilon.mesh.data.meta.DataMeta`), and the classes `ABC_AkWrapper` and `ABC_PolyCell`.

### Fixed

- An entry of `_attr_map_` in a subclass of `PointData` or `CellData` didn't override the entry of the base class.

## [3.5.0]

### Added

- Meshes (`PolyData` and its subclasses), `PointData`, `CellData` and cells can be pickled. A pickled block of a mesh is loaded as the root of a new mesh.
- `IndexManager.in_use`, which tells which indices are in use.

### Changed

- `PolyData.deepcopy` returns a complete copy. Until now the copy lost the configuration, the types of the nested blocks and the origin of the frames, and it had an item with the key `'frame'`. The copy keeps the global indices of the original, and it is still not locked if the original is.
- `IndexManager.recycle` raises a `ValueError` for indices that are not in use or are listed more than once. These were handed out twice later.

### Fixed

- `CellData.set_nodal_distribution_factors` always raised a `KeyError` when called without a key, and failed if the factors were given for all the cells of the mesh.
- `AkWrapper.to_dict` and `AkWrapper.to_list`, and the exports built on them, extended the list passed as `fields`, and failed if it was a tuple.
- `IndexManager.generate` handed out indices twice if there were more recycled indices than requested.
- `PolyData.to_standard_form` and `PolyData.nummrg` renumber the mesh, but blocks added afterwards could get an index that was already in use.
- `PointCloud.closest` and `PointCloud.furthest` returned wrong indices for several targets if the point cloud was a slice of another one.
- `PointCloud.furthest` and `PointCloud.index_of_furthest` failed for several targets given as an array.
- `PolyData.pvplot` removed the color from the configuration of the blocks if it was called with scalars.
- `PolyData.copy` returned a mesh with an additional item with the key `'frame'`.

## [3.4.3]

### Changed

- Requires `sigmaepsilon.math>=2.9.0`, where vectors are rotated about the axes of the ambient frame for any frame.

### Fixed

- `PointCloud.rotate` gave wrong coordinates if the frame of the point cloud was not the ambient frame. It now rotates about the axes of the ambient frame for any frame, the same way `ReferenceFrame.orient` rotates frames. When called with a frame, the points are rotated by the rotation that takes the frame of the point cloud into that frame. This also fixes `PolyData.rotate` and `PolyData.spin` for meshes in such a frame (#174).

## [3.4.2]

### Fixed

- The shape functions of `TET4` didn't sum to one: the first one was 4/3 at its own node and 1/3 at the others. This also affected the shape function matrix, and with it masses, body loads and interpolated values. The derivatives were correct (#171).

## [3.4.1]

### Fixed

- `Gauss_Legendre_Tri_6` returned six identical points on one corner of the triangle. It now returns the correct points and is exact for polynomials up to degree 4 (#168).

## [3.4.0]

### Changed

- `H8_to_TET4` and `H27_to_TET10` now split every hexahedron into 6 tetrahedra instead of 5 (the Kuhn split around the diagonal from local node 0 to local node 6). Code that relies on the old number or order of the tetrahedra must be updated.

### Fixed

- `H8_to_TET4` and `H27_to_TET10` returned non-conforming tetrahedral meshes, which also affected `ribbed_plate(..., tetrahedralize=True)` (#165).

## [3.3.1]

### Fixed

- Nested Numba parallel regions that aborted the process with the `workqueue` threading layer, e.g. in `PolyData.cells_around_cells` and H27 cells (#159).

## [3.2.0]

### Added

- `PolyData.cell_ids`, returning the ids of the cells along the walk.

### Changed

- The build system is now Hatchling, and the project is managed with uv instead of Poetry.
- `PolyData.cell_indices` is deprecated in favour of `PolyData.cell_ids`.

### Removed

- The `has_gid` property and the global index field of `CellData` and `PointData`.

### Fixed

- Cell indices of submeshes that have their own hosting pointcloud (#149).
- A block removed from a `PolyData` instance now gets its own point and cell index managers.

## [3.1.0]

### Added

- Voxelization for triangular meshes as `sigmaepsilon.mesh.voxelize.voxelize_T3_H8`.
- Set operations for cells like `TET4_in_H8` etc. that can be used to calculate intersections for all kinds of meshes. The original reason behind these utilitiy functions is voxelization.

### Changed

- Updated the capabilities of the PyVista plotter with new arguments for opacity, plot style and legend. See the details in the documentation for the `sigmaepsilon.mesh.plotting.pvplot.pvplot` function.

### Fixed

- Fixed the voxelizer `sigmaepsilon.mesh.voxelize.voxelize_TET4_H8`. The new implementation is based on the separating axis theorem and is much more precise.

## [3.0.0]

### Added

- **Voxelization** in the direction H8 -> TET4

### Removed

- **TetGen Dependency and Related Feature**: Removed functionality that was exclusively dependent on TetGen due to licensing incompatibility. TetGen is licensed under the GNU Affero General Public License v3 (AGPL-3.0), which is not compatible with our project's MIT license. This change ensures that our project remains compliant with the MIT license terms.

### Notes

- Users who require the removed functionality can consider using TetGen directly in their own projects while complying with the AGPL-3.0 license. For more information on TetGen and its licensing, please visit the [TetGen project page](http://wias-berlin.de/software/tetgen/).

## [2.0.0] - 2023-09-27

### Added

- Protocols for PointData, CellData, PolyData and PolyCell classes
- Cell interpolators (#7)

### Fixed

- Copy and deepcopy operations (#29).
- Cell class generation (#36).

### Changed

- Class architecture of data structures. Now the geometry is a nested class.

### Removed

- Intermediate, unnecessary geometry classes.
