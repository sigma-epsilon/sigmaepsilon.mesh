from ..config import __haspyvista__
from ..helpers import importers

if not __haspyvista__:  # pragma: no cover

    def from_pv(*_) -> None:
        raise ImportError(
            "You need PyVista for this. Install it with 'pip install pyvista'. "
            "You may also need to restart your kernel and reload the package."
        )

else:
    import pyvista as pv
    from typing import Optional, Union

    from ..data import PolyData, PointData, CellData
    from ..space import CartesianFrame

    from ..helpers import vtk_to_celltype
    from ..utils.space import frames_of_surfaces, frames_of_lines
    from ..utils.topology.nodeorder import topology_from_vtk

    pyVistaLike = Union[pv.PolyData, pv.PointGrid, pv.UnstructuredGrid]

    def from_pv(
        pvobj: pyVistaLike, celltypes: Optional[dict[int, type[CellData]]] = None
    ) -> PolyData:
        """
        Returns a :class:`~sigmaepsilon.mesh.polydata.PolyData` instance from
        a :class:`pyvista.PolyData` or a :class:`pyvista.UnstructuredGrid`
        instance.

        Parameters
        ----------
        pvobj: :class:`pyvista.PolyData` or :class:`pyvista.UnstructuredGrid`
            The object to import.
        celltypes: dict[int, type], Optional
            The classes to use for the cells, by VTK cell type id (for example
            ``{5: MyT3}``). The other cells get the cell types of
            `sigmaepsilon.mesh`. Default is None.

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
        coords, cells_dict = None, None

        if isinstance(pvobj, pv.UnstructuredGrid):
            coords = pvobj.points.astype(float)
            cells_dict = pvobj.cells_dict
        else:
            try:
                ugrid = pvobj.cast_to_unstructured_grid()
                return from_pv(ugrid, celltypes)
            except Exception:
                raise TypeError(f"Can't import from type {type(pvobj)}.")

        GlobalFrame = CartesianFrame(dim=3)
        pd = PointData(x=coords, frame=GlobalFrame)
        polydata = PolyData(pd)

        celltypes = {**vtk_to_celltype, **(celltypes or {})}

        for vtkid, vtktopo in cells_dict.items():
            if vtkid in celltypes:
                celltype: CellData = celltypes[vtkid]
                vtktopo = topology_from_vtk(celltype.Geometry, vtktopo)

                NDIM = celltype.Geometry.number_of_spatial_dimensions
                if NDIM == 1:
                    frames = frames_of_lines(coords, vtktopo)
                elif NDIM == 2:
                    frames = frames_of_surfaces(coords, vtktopo)
                elif NDIM == 3:
                    frames = GlobalFrame

                cd = celltype(topology=vtktopo, frames=frames)
                polydata[vtkid] = PolyData(cd)
            else:  # pragma: no cover
                raise NotImplementedError(
                    f"The element type with vtkId <{vtkid}> is not yet supported here."
                )

        return polydata


importers["PyVista"] = from_pv

__all__ = ["from_pv"]
