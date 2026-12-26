# -*- coding: utf-8 -*-
from functools import partial

from ..geometry import CellGeometry1d
from ..data.celldata import CellData1d
from ..utils.numint import Gauss_Legendre_Line_Grid
from ..utils.cells.l3 import monoms_L3

__all__ = ["L3"]


class L3(CellData1d):
    """
    Class for 3-node line segments.

    Master cell
    -----------
    The master cell is the interval :math:`[-1, 1]` of the coordinate :math:`r`. The
    nodes are at -1, 0 and 1, in this order: the midpoint is node 1. VTK and meshio
    put the midpoint last, and the nodes are reordered when cells are written to or
    read from them (``Geometry.vtk_node_order``).
    The master coordinates of the nodes are given by ``Geometry.master_coordinates()``,
    and :meth:`to_master` maps points to them.

    >>> import numpy as np
    >>> from sigmaepsilon.mesh.cells import L3
    >>> np.round(L3.Geometry.master_coordinates(), 3).tolist()
    [-1.0, 0.0, 1.0]
    """

    label = "L3"

    class Geometry(CellGeometry1d):
        number_of_nodes = 3
        vtk_cell_id = 21
        vtk_node_order = (0, 2, 1)
        monomial_evaluator = monoms_L3
        quadrature = {
            "full": partial(Gauss_Legendre_Line_Grid, 3),
            "geometry": "full",
        }
