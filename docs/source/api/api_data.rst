===============
Data structures
===============

Every mesh is stored in a :class:`~sigmaepsilon.mesh.data.PolyData` instance, which is a subclass of
:class:`~linkeddeepdict.LinkedDeepDict`, therefore essentially being a nest of dictionaries.
Every container in the nest can hold onto points and cells, data attached to
either the points or the cells, or other similar containers. To store data, every container 
contains a data object for points, or cells, or for both.  These data objects wrap themselves
around instances of `awkward.Record`, utilizing their effective memory layout, handling of jagged
data and general numba and gpu support.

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
