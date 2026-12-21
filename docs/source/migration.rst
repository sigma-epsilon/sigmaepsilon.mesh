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
