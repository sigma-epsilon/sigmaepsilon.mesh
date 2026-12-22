====================
Migrating to 4.0
====================

Version 4.0 removes the names that are deprecated in the 3.x releases. Until then
the old names work and issue a ``DeprecationWarning``. Changes of behaviour are
announced with a ``FutureWarning``. Code that runs on the last 3.x release without
these warnings runs on 4.0.

This page grows with every release that deprecates something.

Turn the warnings into errors to find every use of the old names in a test suite:

.. code-block:: shell

   $ pytest -W "error:.*it is removed in 4\.0:DeprecationWarning"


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

The attribute ``db`` of the cells returns the cells themselves, so ``cd.db`` and
``cd.db.db`` still reach the data. Leave it out:

.. list-table::
   :header-rows: 1

   * - Old code
     - New code
   * - ``cd.db.nodes``
     - ``cd.nodes``
   * - ``cd.db["key"]``, ``cd.db.db["key"]``
     - ``cd["key"]``
   * - ``cd.db.fields``, ``cd.db.db.fields``
     - ``cd.fields``
   * - ``cd.db.db`` for the Awkward array
     - ``cd.to_ak()``

This is only about the cells. ``PointData.db`` is still the Awkward array of the points.

A cell type with a data class of its own set it as ``data_class``. Such classes work
until 4.0 with a warning. Derive the cell type from the data class instead:

.. code-block:: python

   import numpy as np
   from sigmaepsilon.mesh.cells import Q4
   from sigmaepsilon.mesh.data import CellData


   class ColoredCells(CellData):
       @property
       def color(self) -> np.ndarray:
           return self._wrapped["color"].to_numpy()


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
``PointData`` override. Overriding the old ones works until 4.0.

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
property. A class that still sets ``_attr_map_`` works until 4.0 with a warning.

.. list-table::
   :header-rows: 1

   * - Old code
     - New code
   * - ``_attr_map_ = {"density": "_density"}`` and a property that reads
       ``self._wrapped["_density"]``
     - ``class Schema: density = FieldSpec(kind="scalar", location="cell")``

.. code-block:: python

   from sigmaepsilon.mesh.data import CellData
   from sigmaepsilon.mesh.data.fields import FieldSpec


   class DenseCells(CellData):
       class Schema:
           density = FieldSpec(kind="scalar", location="cell")

The fields a package declares are versioned with the package. Its root module defines
the version, for example ``__schema_version__ = 1`` in ``mypackage/__init__.py``, and
a class with fields of its own in a package without one can't be created.


Labels
======

*Since 3.6.* Cell types and container classes are registered by their ``label``. A
label can belong to one cell type and one container class. If a class reuses the label
of another one, it is not registered and a ``FutureWarning`` is issued; from 4.0 on it
is an error. Give the class a label of its own:

.. code-block:: python

   from sigmaepsilon.mesh.cells import H8


   class SolidH8(H8):
       label = "H8_Solid"
