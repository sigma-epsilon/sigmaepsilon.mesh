==============
Saving meshes
==============

A mesh is saved with :meth:`~sigmaepsilon.mesh.PolyData.save` and loaded with
:meth:`~sigmaepsilon.mesh.PolyData.load`. The suffix of the file name chooses the
format, and every format keeps everything: the tree of blocks and their classes, the
configuration of every block, the fields with their specs and the frames. The
exports to VTK, PyVista and meshio are for other programs, and lose some of it.

The description of a mesh
=========================

.. automodule:: sigmaepsilon.mesh.io.description
    :members: to_dict, from_dict, check_format

File formats
============

.. automodule:: sigmaepsilon.mesh.io.backends
    :members: StorageBackend, register_backend, backend_for, backends, suffixes, save, load

.. automodule:: sigmaepsilon.mesh.io.backends.npz
    :members: NpzBackend

.. automodule:: sigmaepsilon.mesh.io.backends.hdf5
    :members: Hdf5Backend

Versions and migrations
=======================

.. automodule:: sigmaepsilon.mesh.io.migrations
    :members: migration, migrations, StoredBlock, StoredFields, upgrade, MeshPackageVersionError

Classes on load
===============

.. automodule:: sigmaepsilon.mesh.data.registry
    :members: ClassRegistry, label_chain, load_entry_points

Exports to other programs
=========================

.. autofunction:: sigmaepsilon.mesh.io.to_vtk.to_vtk

.. autofunction:: sigmaepsilon.mesh.io.to_pyvista.to_pv
