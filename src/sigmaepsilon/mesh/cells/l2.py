# -*- coding: utf-8 -*-
from functools import partial

from ..geometry import CellGeometry1d
from ..data.celldata import CellData1d
from ..utils.cells.l2 import (
    shp_L2_multi,
    dshp_L2_multi,
    shape_function_matrix_L2_multi,
    monoms_L2,
)
from ..utils.numint import Gauss_Legendre_Line_Grid

__all__ = ["L2"]


class L2(CellData1d):
    """
    Class for 2-node line segments.

    Master cell
    -----------
    The master cell is the interval :math:`[-1, 1]` of the coordinate :math:`r`.
    Node 0 is at -1 and node 1 at 1.
    The master coordinates of the nodes are given by ``Geometry.master_coordinates()``,
    and :meth:`to_master` maps points to them.

    >>> import numpy as np
    >>> from sigmaepsilon.mesh.cells import L2
    >>> np.round(L2.Geometry.master_coordinates(), 3).tolist()
    [-1.0, 1.0]
    """

    label = "L2"

    class Geometry(CellGeometry1d):
        number_of_nodes = 2
        vtk_cell_id = 3
        shape_function_evaluator = shp_L2_multi
        shape_function_matrix_evaluator = shape_function_matrix_L2_multi
        shape_function_derivative_evaluator = dshp_L2_multi
        monomial_evaluator = monoms_L2
        quadrature = {
            "full": partial(Gauss_Legendre_Line_Grid, 2),
            "geometry": "full",
        }
