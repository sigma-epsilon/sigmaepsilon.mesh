====================
Migrating to 4.0
====================

Version 4.0 removes the names that are deprecated in the 3.x releases, and the
behaviours that 3.x announced with a ``FutureWarning`` change. An old name raises
``AttributeError``, or ``TypeError`` for a keyword of a constructor, and the message
names the replacement.

Code that runs on 3.8 without these warnings runs on 4.0, with the exceptions listed in
`Changes without a warning`_. So the simplest way to migrate is to run the code on 3.8
first, with the warnings turned into errors. Every warning of 3.8 about 4.0 links to
this page, which a filter can match. In the configuration of pytest:

.. code-block:: ini

   [pytest]
   filterwarnings =
       error:.*migration\.html:DeprecationWarning
       error:.*migration\.html:FutureWarning

and in a script, before the package is used:

.. code-block:: python

   import warnings

   warnings.filterwarnings("error", message=".*migration\\.html", category=DeprecationWarning)
   warnings.filterwarnings("error", message=".*migration\\.html", category=FutureWarning)

The patterns go in the configuration, not in ``pytest -W``, which matches the message
as it is written. ``PolyData.cell_indices()`` warns without the link; use ``mesh.id``.

Each section below says in which version the old form was deprecated.


At a glance
===========

The classes have one role each. ``PolyCell`` is merged into ``CellData``, and a cell
type such as ``H8`` is a ``CellData``, so ``mesh.celldata`` is the same object as in
3.x. The old names and their replacements:

.. list-table::
   :header-rows: 1

   * - 3.x
     - 4.0
     - Section
   * - ``PolyCell``, ``PolyCellGeometry1d/2d/3d``
     - ``CellData``, ``CellData1d/2d/3d``, ``CellGeometry1d/2d/3d``
     - `Classes of the cells`_
   * - ``PolyCellProtocol``, ``GeometryProtocol``
     - ``CellDataProtocol``, ``CellGeometryProtocol``
     - `Classes of the cells`_
   * - ``PointDataLike``, ``CellDataLike``, ``PolyCellLike``, ``PolyDataLike``,
       ``MeshDataLike``
     - ``PointDataT``, ``CellDataT``, ``PolyDataT``
     - `Type variables`_
   * - ``ABCMeta_AkWrapper``, ``ABCMeta_PolyCell``, ``AkWrapper``
     - ``DataMeta``, ``PointData``, ``CellData``
     - `Metaclasses`_
   * - ``mesh.pd``, ``mesh.cd``, ``PolyData(pd=..., cd=...)``
     - ``mesh.pointdata``, ``mesh.celldata``, ``PolyData(pointdata=..., celldata=...)``
     - `Keywords and properties`_
   * - ``PointData(coords=...)``, ``H8(topo=...)``, ``L2(areas=...)``
     - ``PointData(x=...)``, ``H8(topology=...)``, ``L2(A=...)``
     - `Keywords and properties`_
   * - ``cd.db``, ``pd.db``, ``cd.nodes``, ``_attr_map_``, ``data_class``
     - ``cd.core``, ``cd.data``, ``cd.connectivity``, a nested ``Schema``, a base class
     - `Storage of point and cell data`_, `Fields of data classes`_
   * - ``PolyData._point_class_``, ``PolyData._point_array_class_``
     - ``PolyData.pointdata_class``, ``PointData.pointcloud_class``
     - `Hooks of subclasses`_
   * - ``mesh.pim``, ``mesh.cim``, ``mesh.cell_ids()``, setting ``id``
     - ``mesh.pointdata.id``, ``mesh.id``; the ids are computed
     - `Ids`_
   * - ``mesh.rotate()``, ``mesh.spin()``, setting ``cd.frames``
     - rotate the coordinates before building the mesh
     - `Frames`_

The other changes of 4.0:

- **Configuration:** ``block.config`` is a pydantic model with the attributes, the
  style and the metadata of a block, instead of a ``DeepDict`` of plotting settings
  (`Configuration of a block`_).
- **Plotting:** PyVista and Matplotlib draw every block with its style; K3D and Plotly
  are removed (`Plotting backends`_, `Plotting with K3D and Plotly`_).
- **Tree:** the items of a mesh are blocks only, and reading a missing key raises
  (`Items`_, `Keys`_).
- **Files:** meshes are saved and loaded with ``save`` and ``load``, and ``to_pv()``
  returns one grid (`Files`_, `Exports to VTK and PyVista`_).


Changes without a warning
-------------------------

These changes can't warn in 3.8, so check them by hand:

- ``block.config`` has a new type (`Configuration of a block`_).
- The columns of the exports have new names (`Names of the exported fields`_).
- ``cd.frames`` is read-only, and ``pd.frame`` returns a copy (`Frames`_).
- ``to_vtk()`` and ``to_pv()`` return one grid (`Exports to VTK and PyVista`_).
- A pickle of 3.x loads without its ids, its configuration and the items that are not
  blocks. Pickles aren't meant to work across major versions, so from 4.0 on keep
  meshes in files (`Files`_).


Type variables
==============

*Deprecated in 3.6.* The type variables are defined once, in
``sigmaepsilon.mesh.typing``.

.. list-table::
   :header-rows: 1

   * - Old name
     - New name
   * - ``PointDataLike``
     - ``PointDataT``
   * - ``CellDataLike``, ``PolyCellLike``
     - ``CellDataT``
   * - ``PolyDataLike``, ``MeshDataLike``
     - ``PolyDataT``


Classes of the cells
====================

*Deprecated in 3.6.* The cells of a block are one object. Until now a cell type, like
``Q4``, was a ``PolyCell`` that kept its data in a separate ``CellData``. ``CellData``
is now the base class of the cell types and has every method of ``PolyCell``, and
``CellData1d``, ``CellData2d`` and ``CellData3d`` are the bases by dimension.

.. list-table::
   :header-rows: 1

   * - Old name
     - New name
   * - ``PolyCell``
     - ``CellData``, or ``CellData1d``, ``CellData2d``, ``CellData3d`` in the bases of a cell type
   * - ``PolyCellGeometry``, ``PolyCellGeometry1d``, ``PolyCellGeometry2d``, ``PolyCellGeometry3d``
     - ``CellGeometry``, ``CellGeometry1d``, ``CellGeometry2d``, ``CellGeometry3d``
   * - ``PolyCellProtocol``
     - ``CellDataProtocol``
   * - ``GeometryProtocol``
     - ``CellGeometryProtocol``

In 3.x the attribute ``db`` of the cells returned the cells themselves, so ``cd.db``
and ``cd.db.db`` still reached the data. It is removed in 4.0. Leave it out:

.. list-table::
   :header-rows: 1

   * - Old code
     - New code
   * - ``cd.db.nodes``
     - ``cd.connectivity``
   * - ``cd.db["key"]``, ``cd.db.db["key"]``
     - ``cd["key"]``
   * - ``cd.db.fields``, ``cd.db.db.fields``
     - ``cd.fields``
   * - ``cd.db.db`` for the Awkward array
     - ``cd.to_ak()``

``PointData.db`` is removed as well, see `Storage of point and cell data`_.

A cell type with a data class of its own set it as ``data_class``. From 4.0 on such a
class raises ``TypeError``. Derive the cell type from the data class instead:

.. code-block:: python

   from sigmaepsilon.mesh.cells import Q4
   from sigmaepsilon.mesh.data import CellData
   from sigmaepsilon.mesh.data.fields import FieldSpec

   __schema_version__ = 1  # the version of the fields of this module, see below


   class ColoredCells(CellData):
       class Schema:
           color = FieldSpec(kind="scalar", location="cell")


   class ColoredQ4(ColoredCells, Q4):
       label = "ColoredQ4"


Keywords and properties
=======================

*Deprecated in 3.6.*

.. list-table::
   :header-rows: 1

   * - Old name
     - New name
   * - ``PolyData(pd=..., cd=...)``
     - ``PolyData(pointdata=..., celldata=...)``
   * - ``PolyData.pd``, ``PolyData.cd``
     - ``PolyData.pointdata``, ``PolyData.celldata``
   * - ``PointData(coords=...)``
     - ``PointData(x=...)``
   * - ``Q4(topo=...)``, and the same for every cell type
     - ``Q4(topology=...)``
   * - ``Q4(pd=...)``
     - ``Q4(pointdata=...)``
   * - ``CellData.pd``
     - ``CellData.pointdata``

Positional arguments are not affected. The keywords ``coords`` and ``topo`` of functions
stay as they are.


Hooks of subclasses
===================

*Deprecated in 3.6.* The class attributes that subclasses of ``PolyData`` and
``PointData`` override. A subclass that overrides an old one raises ``TypeError``.

.. list-table::
   :header-rows: 1

   * - Old name
     - New name
   * - ``PolyData._point_class_``
     - ``PolyData.pointdata_class``
   * - ``PolyData._point_array_class_``
     - ``PointData.pointcloud_class``, and ``PointData.pointcloud()`` for the points of a block


Metaclasses
===========

*Deprecated in 3.6.* There is one metaclass for point data, cell data and cell types.

.. list-table::
   :header-rows: 1

   * - Old name
     - New name
   * - ``typing.abcakwrapper.ABCMeta_AkWrapper``, ``typing.abcpolycell.ABCMeta_PolyCell``
     - ``data.meta.DataMeta``
   * - ``typing.abcakwrapper.ABC_AkWrapper``, ``typing.abcpolycell.ABC_PolyCell``
     - Set ``metaclass=DataMeta``, or subclass ``PointData`` or ``CellData``


Fields of data classes
======================

*Deprecated in 3.7.* A data class declared its fields in ``_attr_map_``, which mapped
the names of the properties to the internal names of the stored columns. It declares
them in a nested ``Schema`` now, as ``FieldSpec`` instances, and every field gets a
property. From 4.0 on a class that sets ``_attr_map_`` raises ``TypeError``.

.. list-table::
   :header-rows: 1

   * - Old code
     - New code
   * - ``_attr_map_ = {"density": "_density"}`` and a property that reads
       ``self._wrapped["_density"]``
     - ``class Schema: density = FieldSpec(kind="scalar", location="cell")``, and
       ``__schema_version__`` in the package

.. code-block:: python

   from sigmaepsilon.mesh.data import CellData
   from sigmaepsilon.mesh.data.fields import FieldSpec

   __schema_version__ = 1  # in the root module of the package


   class DenseCells(CellData):
       class Schema:
           density = FieldSpec(kind="scalar", location="cell")

The fields a package declares are versioned with the package. Its root module defines
the version, for example ``__schema_version__ = 1`` in ``mypackage/__init__.py``, and
a class with fields of its own in a package without one raises ``TypeError``. A
script defines it in the script itself.

Storage of point and cell data
==============================

*Changed in 3.7.* Point and cell data used to wrap an Awkward record, whose fields had
internal names (``"__x"``, ``"_topology"``, ...). Each field is a NumPy array now, a
**core field** declared in the ``Schema`` of the class or a **user field** in
``data``. The two are kept apart, so a user field can have any name. The old forms
warn in 3.x and raise from 4.0 on: an attribute that isn't declared raises
``AttributeError``, also when it is set, and an internal name raises ``KeyError``.

.. list-table::
   :header-rows: 1

   * - Old code
     - New code
   * - ``cd.nodes``, ``cd.has_nodes``
     - ``cd.connectivity``, ``cd.has_connectivity``; ``cd.topology()`` is unchanged
   * - ``L2(topology=..., areas=a)``
     - ``L2(topology=..., A=a)``
   * - ``pd["temperature"].to_numpy()``
     - ``pd["temperature"]``, which is a NumPy array
   * - ``pd.db["temperature"] = values``, ``pd.temperature`` to read it
     - ``pd["temperature"] = values``, or ``pd.data["temperature"] = values``, and
       ``pd.data["temperature"]`` to read it
   * - ``pd["x"]``, ``pd["__x"]``, ``cd["_topology"]``
     - ``pd.x``, ``cd.connectivity``
   * - ``cd._wrapped[key]``, ``cd.db``, ``cd._dbkey_nodes_``, ``PointData._dbkey_x_``
     - ``cd.core`` and ``cd.data``, and the properties of the core fields
   * - ``pd.temperature = values``, which stored no data
     - ``pd.data["temperature"] = values``
   * - attributes of the Awkward record, such as ``cd.layout``
     - ``cd.to_ak()``

Some behaviour changed with the storage:

- Every write is validated against the spec of the field. The first write of a user
  field fixes its spec, its dtype and the shape of its values, and casts must be safe:
  writing floats to the boolean ``activity`` raises ``TypeError``. In 3.x,
  ``pd[key] = value`` replaced a user field with a value that didn't fit it, with a
  ``FutureWarning``; from 4.0 on it raises. Delete the field first to give it another
  spec.
- A single value stands in for every item, for example ``Q4(topology=..., t=0.5)``
  stores the thickness once. Reading it returns a read-only array.
- The internal names of 3.6 have no meaning from 4.0 on: ``cd["_id"] = ...`` stores a
  user field named ``"_id"``. In 3.7 and 3.8 writing one raised ``ValueError``.
- Fields hold regular arrays. A ragged user field warned in 3.7 and 3.8, and raises
  ``ValueError`` from 4.0 on.
- ``pd[0]``, indexing by position, raises ``TypeError``; ``name in pd`` and
  ``pd[name]`` look at the user fields only.

Names of the exported fields
----------------------------

*Changed in 3.7, without a warning.* ``fields``, ``to_dict``, ``to_list``, ``to_ak``,
``to_dataframe`` and ``to_parquet`` name the core fields by their names instead of
the internal names of 3.6. The columns of a DataFrame or a parquet file can't warn,
so code that reads them by an internal name raises ``KeyError``. Rename the columns
you read:

.. list-table::
   :header-rows: 1

   * - 3.6
     - 3.7
   * - ``"__x"``, ``"__activity"``, ``"__id"``
     - ``"x"``, ``"activity"``, ``"id"``
   * - ``"_topology"``, ``"_frames"``, ``"_id"``, ``"_activity"``, ``"_ndf"``
     - ``"connectivity"``, ``"frames"``, ``"id"``, ``"activity"``, ``"ndf"``
   * - ``"_areas"``, ``"_t"``
     - ``"A"``, ``"t"``
   * - an entry of the ``_attr_map_`` of a subclass, such as ``"_K"``
     - its public name, ``"K"``

Selecting fields by an internal name, as in ``cd.to_dataframe(fields=["_topology"])``
or ``cd.to_numpy("_topology")``, warned in 3.7 and 3.8, and raises ``KeyError`` from 4.0
on. A user field with the name of a core field is exported as ``"data.<name>"``.
``from_parquet`` reads the files of 3.7 and later; a parquet file of 3.6 is read by
3.8, which writes it again with the new names. The exports are built from the
arrays of the fields: ``to_ak`` returns regular dimensions (``3 * float64`` instead of
``var * float64``) and no longer goes through Python lists.


Pulling fields between points and cells
---------------------------------------

*Changed in 3.7.* ``pd.pull(name)`` and ``cd.pull(name)`` read the location of a cell
field from its spec. A field with location ``"cell"`` has the same value at every node
of a cell, and a field with location ``"node"`` has a value at each node. In 3.6 the
shape of the array decided: an array of shape ``(nE, nNE)`` was taken as values at the
nodes. Such an array is a field with location ``"cell"`` now, with one value of shape
``(nNE,)`` per cell. In 3.7 and 3.8 ``pull`` still took it as values at the nodes, with
a ``FutureWarning``; from 4.0 on it is pulled as one value per cell. Store values at the
nodes with their location:

.. code-block:: python

    import numpy as np
    from sigmaepsilon.mesh import PolyData, PointData, grid
    from sigmaepsilon.mesh.space import CartesianFrame
    from sigmaepsilon.mesh.cells import H8

    frame = CartesianFrame(dim=3)
    coords, topo = grid(size=(2, 1, 1), shape=(2, 1, 1), eshape="H8")
    mesh = PolyData(PointData(x=coords, frame=frame), H8(topology=topo, frames=frame))

    values = np.random.rand(*topo.shape)
    mesh.celldata["stress"] = values  # 4.0: one value of shape (8,) per cell
    mesh.celldata.data.set("stress_at_nodes", values, location="node")  # 3.7
    mesh.pointdata.pull("stress_at_nodes")

Cell blocks without the field are left out of ``pd.pull`` instead of raising
``KeyError``, and by default the volumes of the cells are normalized over the blocks
that have it. A cell field with components, such as one vector per cell, is pulled
with its component axes, and a point field with components keeps them in
``cd.pull``. Fields with location ``"master"`` can't be pulled yet.


Frames
======

*Changed in 3.8.* The frames of the cells and of the points are fixed after
construction. The cells store their frames in the form they are given in: one frame
for all of them, one for every cell, or a few frames that ``frame_index`` picks from.

.. list-table::
   :header-rows: 1

   * - Old code
     - New code
   * - ``cd.frames = axes`` after construction
     - ``L2(topology=..., frames=axes)``; a cell type that computes its frames
       overrides ``_default_frames_()``
   * - ``L2(topology=..., frames=axes3[orientation])``
     - ``L2(topology=..., frames=axes3, frame_index=orientation)``, which stores the
       3 frames once
   * - ``mesh.rotate(...)``, ``mesh.spin(...)``, ``cd._rotate_(...)``
     - rotate the coordinates before building the mesh, see below

Setting ``cd.frames`` and the rotations warned in 3.8, and raise ``AttributeError``
from 4.0 on. The rotations turned the points and the frames of the cells, but
no data given in them, such as loads in the frames of the cells. Rotate the
coordinates instead:

.. code-block:: python

    import numpy as np
    from sigmaepsilon.mesh import PolyData, PointData, grid
    from sigmaepsilon.mesh.cells import H8
    from sigmaepsilon.mesh.space import PointCloud

    coords, topo = grid(size=(2, 1, 1), shape=(2, 1, 1), eshape="H8")

    # mesh.rotate("Space", [0, 0, np.pi / 2], "XYZ") in 3.7
    x = PointCloud(coords).rotate("Space", [0, 0, np.pi / 2], "XYZ").show()
    mesh = PolyData(PointData(x=x), H8(topology=topo))

    # mesh.spin(...) turned the points about their center
    points = PointCloud(coords)
    center = points.center()
    x = points.centralize().rotate("Space", [0, 0, np.pi / 2], "XYZ").move(center).show()

Two changes can't warn:

- ``cd.frames`` returns a read-only array, and writing into it raises ``ValueError``.
  Copy it first, ``cd.frames.copy()``.
- ``PointData`` keeps a copy of its frame, and ``pd.frame`` returns a new frame
  object. Orienting the frame given to the constructor, or the one returned, no
  longer moves the points.


Ids
===

*Changed in 3.8.* The global ids of the points and the cells are computed from the
place of their block in the mesh: the number of points or cells of the blocks before
it, in tree order (depth first, in the order of insertion), plus the local index.
They are cached while the mesh is locked. Moving a block no longer rewrites its
arrays, and a block outside of a mesh has no ids.

.. list-table::
   :header-rows: 1

   * - Old code
     - New code
   * - ``pd.id = ids``, ``cd.id = ids``, ``H8(..., i=ids)``
     - a numbering of your own in a user field, ``cd.data["number"] = ids``
   * - ``mesh.pim``, ``mesh.cim``
     - ``mesh.pointdata.id``, ``mesh.id``
   * - ``mesh.cell_ids()``, ``mesh.cell_indices()``
     - ``mesh.id``
   * - ``cd.core.set("id", ids)``
     - ``cd.data["number"] = ids``

Setting the ids warned in 3.8, and the ids set were returned instead of the computed
ones; from 4.0 on ``id`` is read-only, the ``id`` and ``i`` keywords of the
constructors raise ``TypeError``, and writing ``id`` as a core field raises
``AttributeError``. The files and pickles of earlier versions load with
computed ids.


Methods on a subtree
====================

*Changed in 3.8.* The cell methods of ``PolyData`` walk the blocks with cells of the
subtree in one order, the order of ``id``, and return one row per cell:

.. code-block:: python

    import numpy as np
    from sigmaepsilon.mesh import PolyData, PointData, grid
    from sigmaepsilon.mesh.cells import H8, L2

    coords, topo = grid(size=(2, 1, 1), shape=(2, 1, 1), eshape="H8")
    mesh = PolyData(PointData(x=coords))
    mesh["Solids"] = PolyData(H8(topology=topo))
    mesh["Beams"] = PolyData(L2(topology=topo[:, :2], A=0.01))

    mesh.id                  # [0, 1, 2, 3]
    mesh.celltypes()         # ['H8', 'H8', 'L2', 'L2']
    mesh.lengths()           # [nan, nan, 1.0, 1.0]
    mesh.volume()            # 2.02
    mesh.cells_coords()      # a JaggedArray: rows of 8 and 2 points

Results that changed:

- ``areas()`` gives the surface areas of the 2d cells, and ``NaN`` for the other
  cells, instead of leaving out the 3d blocks and giving the cross-sectional areas
  ``A`` of the 1d cells. ``area()``, ``length()`` and ``volume()`` ignore the ``NaN``
  rows.
- ``topology()`` returns global point ids, which index ``mesh.root.coords()``: the ids
  of the points of a block add the number of points of the blocks before it. They are
  the ids of 3.7 for a mesh with one point cloud. ``block.celldata.topology()`` keeps
  the indices into the points of the block.
- ``cells_coords()`` and ``centers()`` work over blocks with different cell types and
  several point clouds.

``cell_field(name, missing="raise", fill_value=None)`` reads a field of the cells of a
subtree; ``missing="fill"`` fills the rows of the blocks without it. A package adds a
method of its own with the decorator ``sigmaepsilon.mesh.data.cascade.cascade``.

A 2d cell without a thickness ``t`` and a 1d cell without a cross-sectional area
``A`` count as 1.0 in a volume, with a ``FutureWarning``; from 4.0 on ``volumes()``
raises ``ValueError``. Give them to the cells, ``L2(topology=..., A=0.01)``, or, from
4.0 on, to the configuration of their block or of a block above it,
``mesh["Frame"].config.attrs.A = 0.01`` (see `Configuration of a block`_). The
default weights of ``pull`` and ``nodal_distribution_factors`` use the length or
the area of these cells, without a warning.


Keys
====

*Changed in 3.8.* Reading a missing key of an unlocked mesh creates an empty block
and warns with a ``FutureWarning``. *Changed in 4.0.* It raises ``KeyError``, on a
locked mesh too (``DeepDictLockedError`` before), and names close matches, e.g.
``No block 'Solds' in the root (did you mean 'Solids'?)``. Create nested blocks with
a tuple key:

.. list-table::
   :header-rows: 1

   * - Old code
     - New code
   * - ``mesh["A"]["Part1"] = PolyData(...)``, where ``"A"`` doesn't exist
     - ``mesh["A", "Part1"] = PolyData(...)``


Items
=====

*Changed in 3.8.* The items of a ``PolyData`` are blocks. In 3.x an item of another
type is still stored, with a ``FutureWarning``. *Changed in 4.0.* It raises
``TypeError``, and so do keywords of the constructor that are not blocks. A pickle of
3.x is loaded without the items that are not blocks, with a ``UserWarning`` that
names them. ``frame=`` is one of
them: it never set a frame, it stored the frame as an item named ``'frame'``, so the
points kept their own frame.

.. list-table::
   :header-rows: 1

   * - Old code
     - New code
   * - ``PolyData(pd, cd, frame=frame)``
     - ``PolyData(PointData(x=coords, frame=frame), cd)``
   * - ``mesh["Solids"]["material"] = "steel"``
     - an attribute of the block, ``mesh["Solids"].config.attrs.material = "steel"``
       (4.0), or the metadata of another tool, ``mesh["Solids"].config.meta["tool"]``
   * - ``mesh["Solids"]["density"] = values``, one value per cell
     - ``mesh["Solids"].celldata.data["density"] = values``

The configuration of a block changes in 4.0, see `Configuration of a block`_.


Configuration of a block
========================

*Changed in 4.0, without a transition.* ``block.config`` is a pydantic model, an
instance of the ``config_class`` of the class of the block, instead of a ``DeepDict``
of plotting settings. It has three parts:

- ``config.attrs``: the attributes of the block, e.g. ``material``, ``name``, the
  thickness ``t`` of 2d cells and the cross-sectional area ``A`` of 1d cells. The
  attributes ``material``, ``t`` and ``A`` cascade: a block that doesn't set them takes
  them from the nearest block above it. Undeclared keys are allowed, with JSON values,
  and don't cascade.
- ``config.style``: how the block looks, for every backend. Every property cascades,
  and an unknown name raises. ``config.backend_styles[backend]`` overrides properties
  for one backend, ``config.named_styles[name]`` holds alternative styles, and
  ``config.style.backend_options[backend]`` holds keyword arguments passed to one
  backend as they are.
- ``config.meta``: the metadata of other tools, namespaced by tool, never read by the
  library.

The configuration holds only the values set on the block; ``block.resolved_attrs()``
and ``block.resolved_style(backend)`` return them together with what the blocks above
set. The defaults of the backends for a kind of cells, e.g. lines drawn as black tubes
by PyVista, are presets of ``sigmaepsilon.mesh.plotting``, changed with
``presets("pyvista", dim=1)``; ``LineData`` no longer writes them into every block.

.. list-table::
   :header-rows: 1

   * - Old code
     - New code
   * - ``block.config["pyvista", "plot", "color"] = "red"``,
       ``block.config[PolyData._pv_config_key_]["color"] = "red"``
     - ``block.config.style.color = "red"``
   * - ``"line_width"``, ``"render_lines_as_tubes"``, ``"show_edges"``,
       ``"edge_color"``, ``"opacity"``, ``"cmap"``, ``"point_size"``
     - ``line_width`` (1d cells) or ``edge_width`` (the edges of 2d and 3d cells),
       ``tube``, ``show_edges``, ``edge_color``, ``opacity``, ``cmap``, ``point_size``
       of ``config.style``
   * - other keyword arguments of PyVista, e.g. ``"scalars"``, ``"label"``,
       ``"style"``
     - ``block.config.style.backend_options["pyvista"] = {"label": "beams"}``
   * - ``mesh.pvplot(config_key=("pyvista", "plot"))``
     - ``mesh.pvplot()``, which uses the style of the blocks
   * - several configurations, ``config["A", ...]`` and ``config["B", ...]``, chosen
       with ``config_key=["B"]``
     - ``block.config.named_styles["B"] = Style(line_width=3)``, chosen with
       ``mesh.pvplot(style="B")``
   * - ``pvplot(style="wireframe")``, the representation of PyVista
     - ``block.config.style.backend_options["pyvista"] = {"style": "wireframe"}``;
       ``style`` names a named style
   * - ``block.config["k3d", "plot", ...]``
     - the style of the block, ``block.config.style``, for PyVista or Matplotlib (K3D
       is removed, see `Plotting with K3D and Plotly`_)
   * - ``_init_config_`` of a subclass
     - a preset, ``register_preset("pyvista", celltype="MyCell", style=Style(...))``,
       or a ``config_class`` with models of its own

The configuration is copied and pickled with the block. A pickle of 3.x loads with an
empty configuration.


Plotting with K3D and Plotly
============================

*Deprecated in 3.8, removed in 4.0.* The support of K3D and Plotly is removed, with the
functions and methods below, the flags ``__hask3d__`` and ``__hasplotly__`` of
``sigmaepsilon.mesh.config``, and the backends ``"k3d"`` and ``"plotly"`` of ``plot``,
which raise ``ValueError``. Plot with PyVista or Matplotlib instead.

.. list-table::
   :header-rows: 1

   * - Old code
     - New code
   * - ``mesh.k3dplot(...)``, ``mesh.plot(backend="k3d", ...)``
     - ``mesh.pvplot(...)``, ``mesh.plot(backend="pyvista", ...)``
   * - ``mesh.to_k3d()``, ``sigmaepsilon.mesh.io.to_k3d``
     - ``mesh.to_pv()``
   * - ``sigmaepsilon.mesh.plotting.k3dplot``
     - ``sigmaepsilon.mesh.plotting.pvplot``
   * - ``plot_lines_plotly``, ``scatter_lines_plotly``, ``scatter_points_plotly``,
       ``triplot_plotly`` of ``sigmaepsilon.mesh.plotting``
     - ``mesh.pvplot(...)``, or ``triplot_mpl_mesh`` and ``triplot_mpl_data`` of
       ``sigmaepsilon.mesh.plotting`` for triangles with Matplotlib
   * - ``line_mesh.plot()``, ``line_mesh.plot(backend="plotly")``
     - ``line_mesh.plot()`` (PyVista), or ``line_mesh.plot(backend="matplotlib")``

In 3.8, ``LineData.plot`` plots with Plotly by default and warns with a
``FutureWarning`` without a backend. From 4.0 on the default backend is PyVista, as for
every mesh.


Plotting backends
=================

*Changed in 4.0.* ``mesh.plot(backend=None, style="default", skip_unsupported=False,
**kwargs)`` plots a mesh with one backend, every block with its style (see
`Configuration of a block`_):

- Without a backend, PyVista is used. If PyVista isn't installed, matplotlib is used
  with a warning if it can draw every block, otherwise ``plot`` raises
  ``ImportError``.
- ``backend="matplotlib"`` draws 1d and 2d cells, on 3d axes if the points are not in
  a plane z = 0, and returns the axes. It raises ``ValueError`` for 3d cells, naming
  their blocks; ``skip_unsupported=True`` draws the rest.
- ``mesh.pvplot(...)`` stays the shortcut for ``mesh.plot(backend="pyvista", ...)``.

.. list-table::
   :header-rows: 1

   * - Old code
     - New code
   * - ``line_mesh.plot()`` (Plotly)
     - ``line_mesh.plot()`` (PyVista), or ``line_mesh.plot(backend="matplotlib")``
   * - ``mesh.plot(backend="vtk")`` of ``LineData``
     - ``mesh.plot(backend="pyvista")``
   * - ``triplot_mpl_mesh(triobj)`` for a mesh of triangles
     - ``mesh.plot(backend="matplotlib")`` for any 1d and 2d cells

A package draws its own cells with a renderer, ``@register_renderer("pyvista",
celltype="MyCell")`` on a subclass of ``sigmaepsilon.mesh.plotting.Renderer``,
registered in a module named by an entry point of the group
``sigmaepsilon.mesh.renderers``.


Labels
======

*Since 3.6.* Cell types and container classes are registered by their ``label``. A
label can belong to one cell type and one container class. If a class reuses the label
of another one, the class raises ``ValueError`` (a ``FutureWarning`` in 3.x, which
left the class unregistered). Give the class a label of its own:

.. code-block:: python

   from sigmaepsilon.mesh.cells import H8


   class SolidH8(H8):
       label = "H8_Solid"


Files
=====

*New in 4.0.* A mesh is saved with ``save`` and loaded with ``load``, in the format
named by the suffix of the file name: ``.npz``, which needs nothing else, or ``.h5``,
which needs ``h5py`` (``pip install sigmaepsilon.mesh[hdf5]``). A file keeps the blocks
and their classes, the configuration, the fields with their specs and the frames.
Pickles are not compatible across major versions, so keep meshes in files:

.. code-block:: python

   import numpy as np
   from sigmaepsilon.mesh import PolyData, PointData
   from sigmaepsilon.mesh.cells import T3

   mesh = PolyData(PointData(x=np.eye(3)), T3(topology=np.array([[0, 1, 2]])))
   mesh.save("model.npz")
   mesh = PolyData.load("model.npz")

A package whose classes are saved in files names the module that defines them in an
entry point of the group ``sigmaepsilon.mesh.classes``, so that a file opens with its
classes without importing the package by hand. When it changes a core field it owns,
it raises its ``__schema_version__`` and registers a migration with
``@sigmaepsilon.mesh.io.migration(package, from_version, to_version)``.


Exports to VTK and PyVista
==========================

*Changed in 4.0.* ``to_vtk()`` and ``to_pv()`` return one grid of the subtree instead
of a list with a grid for each cell block: the points the cells use, the cells in tree
order with their VTK cell types, and the user fields that every block has. The
``deepcopy`` keyword is removed. ``multiblock=True`` still gives a grid for each block,
named by the path of the block.

.. list-table::
   :header-rows: 1

   * - Old code
     - New code
   * - ``mesh.to_pv()[0]``, ``mesh.to_pv(multiblock=False)[0]``
     - ``mesh.to_pv()``
   * - ``mesh.to_pv(deepcopy=True)``, ``mesh.to_vtk(deepcopy=True)``
     - ``mesh.to_pv()``, ``mesh.to_vtk()``: the arrays are always copied
