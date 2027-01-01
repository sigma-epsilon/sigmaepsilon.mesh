# -*- coding: utf-8 -*-
import numpy as np

from .config import __hasvtk__

if __hasvtk__:
    import vtk
    from vtk.util.numpy_support import (
        get_numpy_array_type,
        numpy_to_vtk as np2vtk,
    )
    from vtk.numpy_interface import dataset_adapter as dsa


def mesh_to_vtkdata(coords, topo, deepcopy=True):
    if not __hasvtk__:
        raise ImportError
    # points
    vtkpoints = vtk.vtkPoints()
    vtkpoints.SetData(np2vtk(coords, deep=deepcopy))
    # cells
    n_cells, n_nodes = topo.shape
    id_type = get_numpy_array_type(vtk.VTK_ID_TYPE)
    offsets = np.arange(n_cells + 1, dtype=id_type) * n_nodes
    connectivity = topo.astype(id_type, order="C", casting="safe", copy=False).ravel()
    vtkcells = vtk.vtkCellArray()
    # Use concrete integer arrays: VTK 9.3 rewraps vtkIdTypeArray in SetData,
    # losing the reference to the NumPy buffer for shallow copies.
    vtkcells.SetData(
        np2vtk(offsets, deep=deepcopy, array_type=vtk.VTK_ID_TYPE_IMPL),
        np2vtk(connectivity, deep=deepcopy, array_type=vtk.VTK_ID_TYPE_IMPL),
    )
    # return points and cells
    return vtkpoints, vtkcells


def mesh_to_UnstructuredGrid(coords, topo, vtkCellType, deepcopy=True):
    vtkpoints, vtkcells = mesh_to_vtkdata(
        coords.astype(np.float64), topo.astype(np.int64), deepcopy
    )
    ugrid = vtk.vtkUnstructuredGrid()
    ugrid.SetPoints(vtkpoints)
    ugrid.SetCells(vtkCellType, vtkcells)
    return ugrid


def mesh_to_PolyData(coords, topo, deepcopy=True):
    vtkpoints, vtkcells = mesh_to_vtkdata(coords, topo, deepcopy)
    vtkPolyData = vtk.vtkPolyData()
    vtkPolyData.SetPoints(vtkpoints)
    vtkPolyData.SetPolys(vtkcells)
    vtkPolyData.Modified()
    return vtkPolyData


def PolyData_to_mesh(pd, v=0):
    if v == 0:
        coords = pd.points.astype(float)
        ugrid = pd.cast_to_unstructured_grid()
        topo = ugrid.cells_dict
    elif v == 1:
        with dsa.WrapDataObject(pd) as wrapper:
            coords = wrapper.Points
            topo = wrapper.Polygons
    elif v == 2:
        coords = vtk_to_numpy(pd.GetPoints().GetData())
        topo = vtk_to_numpy(pd.GetPolys().GetData())
    return coords, topo
