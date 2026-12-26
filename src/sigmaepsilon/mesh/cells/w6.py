from typing import Tuple, List

import numpy as np
from numpy import ndarray
from sympy import symbols

from ..geometry import CellGeometry3d
from ..data.celldata import CellData3d
from ..utils.numint import Gauss_Legendre_Wedge_3x2
from ..utils.cells.w6 import monoms_W6


class W6(CellData3d):
    """
    Class for 6-noded trilinear wedges.

    Master cell
    -----------
    The master cell is the triangle of :class:`T3` in :math:`(r, s)` times the
    interval :math:`[-1, 1]` of :math:`t`. Nodes 0 to 2 are the corners of the
    bottom triangle :math:`t = -1`, counterclockwise, and nodes 3 to 5 the corners
    above them on the top triangle :math:`t = 1`.
    The master coordinates of the nodes are given by ``Geometry.master_coordinates()``,
    and :meth:`to_master` maps points to them.
    """

    label = "W6"

    class Geometry(CellGeometry3d):
        number_of_nodes = 6
        vtk_cell_id = 13
        monomial_evaluator = monoms_W6
        quadrature = {
            "full": Gauss_Legendre_Wedge_3x2,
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
            monoms = [1, r, s, t, r * t, s * t]
            return locvars, monoms

        @classmethod
        def master_coordinates(cls) -> ndarray:
            return np.array(
                [
                    [-1 / 3, -1 / 3, -1.0],
                    [2 / 3, -1 / 3, -1.0],
                    [-1 / 3, 2 / 3, -1.0],
                    [-1 / 3, -1 / 3, 1.0],
                    [2 / 3, -1 / 3, 1.0],
                    [-1 / 3, 2 / 3, 1.0],
                ]
            )

        @classmethod
        def master_center(cls) -> ndarray:
            return np.array([[0.0, 0.0, 0.0]], dtype=float)

        @classmethod
        def tetmap(cls) -> ndarray:
            return np.array(
                [[0, 1, 2, 4], [3, 5, 4, 2], [2, 5, 0, 4]],
                dtype=int,
            )
