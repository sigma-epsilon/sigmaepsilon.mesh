===============
Data structures
===============

Every mesh is stored in a :class:`~sigmaepsilon.mesh.data.PolyData` instance, which is a subclass of
:class:`~sigmaepsilon.deepdict.DeepDict`, therefore essentially being a nest of dictionaries.
Every container in the nest can hold onto points and cells, data attached to
either the points or the cells, or other similar containers. To store data, every container
contains a data object for points, or cells, or for both. These data objects hold their fields
as NumPy arrays: the core fields declared in the ``Schema`` of their class, and the user fields.

.. automodule:: sigmaepsilon.mesh.data
    :members:

Fields
------

The specs of the fields of point and cell data, and the validation of their values.

.. automodule:: sigmaepsilon.mesh.data.fields
    :members: FieldSpec, FieldHost, infer_spec, complete_spec, validate_value, item_shape, FieldStore, Fields, CoreFields, UserFields

Schemas
-------

The core fields of the data classes, declared in a nested ``Schema`` and merged along the class hierarchy.

.. automodule:: sigmaepsilon.mesh.data.schema
    :members: Schema, FieldOwner, merge_schemas, find_package

Frames
------

The frames of the cells of a block, stored once for all cells, once per cell, or as a few frames with an index per cell.

.. automodule:: sigmaepsilon.mesh.data.frames
    :members: FrameStorage

Methods on a subtree
--------------------

The decorator that makes a method of one cell block cascade over the blocks with cells
of a subtree, in tree order.

.. automodule:: sigmaepsilon.mesh.data.cascade
    :members: cascade, jagged_rows

Storage
-------

The common base of point and cell data, and the compatibility with the storage of version 3.6.

.. automodule:: sigmaepsilon.mesh.data.holder
    :members: FieldHolder

.. automodule:: sigmaepsilon.mesh.data.compat
    :members: LegacyArray, LegacyRecord, GuardedUserFields
