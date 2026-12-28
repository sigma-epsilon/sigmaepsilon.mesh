from ..config import __hasvtk__
from ..helpers import exporters

if not __hasvtk__:  # pragma: no cover

    def to_vtk(*_, **__) -> None:
        raise ImportError(
            "You need VTK for this. Install it with 'pip install vtk'. "
            "You may also need to restart your kernel and reload the package."
        )

else:
    from typing import Union

    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

    from ..data import PolyData
    from ._grid import GridArrays, grid_arrays

    def _block_name(block: PolyData, depth: int) -> str:
        return "/".join(str(key) for key in block.address[depth:]) or "root"

    def _ugrid(arrays: GridArrays) -> vtk.vtkUnstructuredGrid:
        points = vtk.vtkPoints()
        points.SetData(numpy_to_vtk(arrays.points, deep=True))
        cells = vtk.vtkCellArray()
        cells.SetData(
            numpy_to_vtkIdTypeArray(arrays.offsets, deep=True),
            numpy_to_vtkIdTypeArray(arrays.connectivity, deep=True),
        )
        types = numpy_to_vtk(
            arrays.celltypes, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR
        )
        ugrid = vtk.vtkUnstructuredGrid()
        ugrid.SetPoints(points)
        ugrid.SetCells(types, cells)
        for data, values in (
            (ugrid.GetPointData(), arrays.point_data),
            (ugrid.GetCellData(), arrays.cell_data),
        ):
            for name, value in values.items():
                array = numpy_to_vtk(value, deep=True)
                array.SetName(name)
                data.AddArray(array)
        return ugrid

    def to_vtk(
        obj: PolyData, multiblock: bool = False
    ) -> Union[vtk.vtkUnstructuredGrid, vtk.vtkMultiBlockDataSet]:
        """
        Returns the cells of a mesh, or of the subtree of a block, as a `VTK`
        object, for other programs: the configuration, the frames of the cells and
        the fields that don't fit VTK are left out.

        The grid has the points the cells use, in the frame of the root and the
        order of their global ids, and the cells in tree order, each with its VTK
        cell type. It holds the user fields that every block has with the same spec:
        those of the cells with one value per cell, and those of the points.

        .. versionchanged:: 4.0.0
            One grid of the subtree instead of a list of grids of its blocks, with
            the fields; the `deepcopy` keyword is removed, the arrays are copied.

        Parameters
        ----------
        obj: :class:`~sigmaepsilon.mesh.PolyData`
            The mesh, or a block of a mesh.
        multiblock: bool, Optional
            If True, a `vtkMultiBlockDataSet` with a grid for each cell block, named
            by the path of the block. Default is False.

        Returns
        -------
        vtk.vtkUnstructuredGrid or vtk.vtkMultiBlockDataSet

        Raises
        ------
        ValueError
            If the subtree has no cells.

        Examples
        --------
        >>> import numpy as np
        >>> from sigmaepsilon.mesh import PolyData, PointData
        >>> from sigmaepsilon.mesh.cells import L2, T3
        >>> x = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
        >>> mesh = PolyData(PointData(x=x))
        >>> mesh["Lines"] = PolyData(L2(topology=np.array([[0, 1]]), A=1.0))
        >>> mesh["Faces"] = PolyData(T3(topology=np.array([[0, 1, 2]]), t=1.0))
        >>> grid = mesh.to_vtk()
        >>> grid.GetNumberOfCells(), grid.GetNumberOfPoints()
        (2, 3)
        >>> mesh.to_vtk(multiblock=True).GetNumberOfBlocks()
        2
        """
        blocks = list(obj.cellblocks(inclusive=True))
        if not blocks:
            raise ValueError(f"the block {obj.address} has no cells to export")
        if not multiblock:
            return _ugrid(grid_arrays(obj, blocks))
        depth = len(obj.address)
        result = vtk.vtkMultiBlockDataSet()
        result.SetNumberOfBlocks(len(blocks))
        for i, block in enumerate(blocks):
            result.SetBlock(i, _ugrid(grid_arrays(obj, [block])))
            result.GetMetaData(i).Set(
                vtk.vtkCompositeDataSet.NAME(), _block_name(block, depth)
            )
        return result

    exporters["vtk"] = to_vtk

__all__ = ["to_vtk"]
