from typing import Tuple, List
from functools import partial

from sympy import symbols
import numpy as np
from numpy import ndarray

from ..geometry import CellGeometry3d
from ..data.celldata import CellData3d
from ..utils.cells.h8 import (
    shp_H8_multi,
    dshp_H8_multi,
    shape_function_matrix_H8_multi,
    monoms_H8,
)
from ..utils.numint import Gauss_Legendre_Hex_Grid


class H8(CellData3d):
    """
    Class for 8-node hexahedra.

    ::
        top      bottom
        7--6      3--2
        |  |      |  |
        4--5      0--1

    Master cell
    -----------
    The master cell is the cube :math:`[-1, 1]^3` of the coordinates :math:`(r, s,
    t)`. Nodes 0 to 3 are the corners of the bottom face :math:`t = -1`,
    counterclockwise from :math:`(-1, -1, -1)`, and nodes 4 to 7 the corners above
    them on the top face :math:`t = 1`.
    The master coordinates of the nodes are given by ``Geometry.master_coordinates()``,
    and :meth:`to_master` maps points to them.
    """

    label = "H8"

    class Geometry(CellGeometry3d):
        number_of_nodes = 8
        vtk_cell_id = 12
        shape_function_evaluator = shp_H8_multi
        shape_function_matrix_evaluator = shape_function_matrix_H8_multi
        shape_function_derivative_evaluator = dshp_H8_multi
        monomial_evaluator = monoms_H8
        quadrature = {
            "full": partial(Gauss_Legendre_Hex_Grid, 2, 2, 2),
            "geometry": "full",
        }

        @classmethod
        def polybase(cls) -> Tuple[List]:
            """
            Retruns the polynomial base of the master element.

            Returns
            -------
            list
                A list of SymPy symbols.
            list
                A list of monomials.
            """
            locvars = r, s, t = symbols("r s t", real=True)
            monoms = [1, r, s, t, r * s, r * t, s * t, r * s * t]
            return locvars, monoms

        @classmethod
        def master_coordinates(cls) -> ndarray:
            """
            Returns local coordinates of the cell.

            Returns
            -------
            numpy.ndarray
            """
            return np.array(
                [
                    [-1.0, -1.0, -1],
                    [1.0, -1.0, -1.0],
                    [1.0, 1.0, -1.0],
                    [-1.0, 1.0, -1.0],
                    [-1.0, -1.0, 1.0],
                    [1.0, -1.0, 1.0],
                    [1.0, 1.0, 1.0],
                    [-1.0, 1.0, 1.0],
                ]
            )

        @classmethod
        def master_center(cls) -> ndarray:
            """
            Returns the local coordinates of the center of the cell.

            Returns
            -------
            numpy.ndarray
            """
            return np.array([0.0, 0.0, 0.0])

        @classmethod
        def tetmap(cls) -> np.ndarray:
            return np.array(
                [[1, 2, 0, 5], [3, 0, 2, 7], [5, 4, 7, 0], [6, 5, 7, 2], [0, 2, 7, 5]],
                dtype=int,
            )
