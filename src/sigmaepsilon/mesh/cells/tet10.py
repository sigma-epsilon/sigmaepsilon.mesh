from typing import Tuple, List

import numpy as np
from numpy import ndarray
from sympy import symbols

from ..geometry import CellGeometry3d
from ..data.celldata import CellData3d
from ..utils.cells.tet10 import (
    monoms_TET10,
)
from ..utils.numint import Gauss_Legendre_Tet_4


class TET10(CellData3d):
    """
    Class for 10-node tetrahedra.

    Master cell
    -----------
    The master cell is the tetrahedron of :class:`TET4`, with the corners (-1/3,
    -1/3, -1/3), (2/3, -1/3, -1/3), (-1/3, 2/3, -1/3) and (-1/3, -1/3, 2/3). Nodes 0
    to 3 are the corners and nodes 4 to 9 are the midpoints of the edges 0-1, 1-2,
    2-0, 0-3, 1-3 and 2-3.
    The master coordinates of the nodes are given by ``Geometry.master_coordinates()``,
    and :meth:`to_master` maps points to them.
    """

    label = "TET10"

    class Geometry(CellGeometry3d):
        number_of_nodes = 10
        vtk_cell_id = 24
        monomial_evaluator = monoms_TET10
        quadrature = {
            "full": Gauss_Legendre_Tet_4,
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
            monoms = [1, r, s, t, r * s, r * t, s * t, r**2, s**2, t**2]
            return locvars, monoms

        @classmethod
        def master_coordinates(cls) -> ndarray:
            return np.array(
                [
                    [-1 / 3, -1 / 3, -1 / 3],
                    [2 / 3, -1 / 3, -1 / 3],
                    [-1 / 3, 2 / 3, -1 / 3],
                    [-1 / 3, -1 / 3, 2 / 3],
                    [1 / 6, -1 / 3, -1 / 3],
                    [1 / 6, 1 / 6, -1 / 3],
                    [-1 / 3, 1 / 6, -1 / 3],
                    [-1 / 3, -1 / 3, 1 / 6],
                    [1 / 6, -1 / 3, 1 / 6],
                    [-1 / 3, 1 / 6, 1 / 6],
                ]
            )

        @classmethod
        def master_center(cls) -> ndarray:
            return np.array([[0.0, 0.0, 0.0]], dtype=float)

        @classmethod
        def tetmap(cls, subdivide: bool = True) -> np.ndarray:
            if subdivide:
                raise NotImplementedError
            else:
                return np.array([[0, 1, 2, 3]], dtype=int)
