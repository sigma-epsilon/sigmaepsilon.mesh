# -*- coding: utf-8 -*-
import numpy as np
from numpy import ndarray
from sympy import symbols, Symbol

from ..geometry import CellGeometry2d
from ..data.celldata import CellData2d
from ..utils.numint import Gauss_Legendre_Tri_1
from ..utils.cells.t3 import (
    shp_T3_multi,
    dshp_T3_multi,
    shape_function_matrix_T3_multi,
    monoms_T3,
)
from ..utils.utils import points_of_cells
from ..utils.tri import area_tri_bulk


class T3(CellData2d):
    """
    Class for 3-noded triangles.

    Master cell
    -----------
    The master cell is the triangle with the corners (-1/3, -1/3), (2/3, -1/3) and
    (-1/3, 2/3), which is :math:`r \\ge -1/3`, :math:`s \\ge -1/3`, :math:`r + s
    \\le 1/3`, with its centroid at the origin. The nodes are the corners,
    counterclockwise.
    The master coordinates of the nodes are given by ``Geometry.master_coordinates()``,
    and :meth:`to_master` maps points to them.

    >>> import numpy as np
    >>> from sigmaepsilon.mesh.cells import T3
    >>> np.round(T3.Geometry.master_coordinates(), 3).tolist()
    [[-0.333, -0.333], [0.667, -0.333], [-0.333, 0.667]]

    Example
    -------
    >>> from sigmaepsilon.mesh import TriMesh, CartesianFrame, PointData, triangulate
    >>> from sigmaepsilon.mesh.cells import T3 as CellData
    >>> frame = CartesianFrame(dim=3)
    >>> coords, topo, _ = triangulate(size=(800, 600), shape=(10, 10))
    >>> pd = PointData(x=coords, frame=frame)
    >>> cd = CellData(topology=topo)
    >>> trimesh = TriMesh(pd, cd)
    >>> np.isclose(trimesh.area(), 480000.0)
    True

    """

    label = "T3"

    class Geometry(CellGeometry2d):
        number_of_nodes = 3
        vtk_cell_id = 5
        shape_function_evaluator = shp_T3_multi
        shape_function_matrix_evaluator = shape_function_matrix_T3_multi
        shape_function_derivative_evaluator = dshp_T3_multi
        monomial_evaluator = monoms_T3
        quadrature = {
            "full": Gauss_Legendre_Tri_1,
            "geometry": "full",
        }

        @classmethod
        def trimap(cls) -> ndarray[int]:
            """
            Returns a mapping used to transform the topology to triangles.
            This is only implemented here for standardization.
            """
            return np.array([[0, 1, 2]], dtype=int)

        @classmethod
        def polybase(cls) -> tuple[list[Symbol], list[int, Symbol]]:
            """
            Retruns the polynomial base of the master element.

            Returns
            -------
            list
                A list of SymPy symbols.
            list
                A list of monomials.
            """
            locvars = r, s = symbols("r s", real=True)
            monoms = [1, r, s]
            return locvars, monoms

        @classmethod
        def master_coordinates(cls) -> ndarray[float]:
            """
            Returns local coordinates of the master cell relative to the origo
            of the master cell.

            Returns
            -------
            numpy.ndarray
            """
            return np.array([[-1 / 3, -1 / 3], [2 / 3, -1 / 3], [-1 / 3, 2 / 3]])

        @classmethod
        def master_center(cls) -> ndarray[float]:
            """
            Returns the center of the master cell relative to the origo
            of the master cell.

            Returns
            -------
            numpy.ndarray
            """
            return np.array([[0.0, 0.0]], dtype=float)

    def to_triangles(self) -> ndarray[int]:
        """
        Returns the topology as triangles in the form of a 2d integer NumPy array.
        """
        return self.topology().to_numpy()

    def areas(self, *_, **__) -> ndarray[float]:
        """
        Returns the areas of the cells as a 1d NumPy array.
        """
        coords = self.container.source().coords()
        topo = self.topology().to_numpy()
        frames = self._frame_storage_()
        ec = points_of_cells(
            coords, topo, local_axes=frames.axes, frame_index=frames.index
        )
        return area_tri_bulk(ec)

    @classmethod
    def from_TriMesh(
        cls, *args, coords: ndarray = None, topo: ndarray = None, **__
    ) -> tuple[ndarray[float], ndarray[int]]:
        from sigmaepsilon.mesh.data.trimesh import TriMesh

        if len(args) > 0 and isinstance(args[0], TriMesh):
            mesh = args[0]
            return mesh.coords(), mesh.topology().to_numpy()
        elif coords is not None and topo is not None:
            return coords, topo
        else:
            raise NotImplementedError
