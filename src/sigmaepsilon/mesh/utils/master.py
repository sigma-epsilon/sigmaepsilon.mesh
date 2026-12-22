"""
Mapping points between physical coordinates and the master coordinates of cells.

The master coordinates of a point are found by Newton's method on the
isoparametric map of a cell, :math:`\\mathbf{x}(\\boldsymbol{\\xi}) = \\sum_i
N_i(\\boldsymbol{\\xi}) \\mathbf{x}_i` [1]_. Cells with fewer dimensions than the
space (lines and surfaces in 3d) use the Gauss-Newton form [2]_, which finds the
master coordinates of the closest point of the cell.

References
----------
.. [1] O. C. Zienkiewicz, R. L. Taylor and J. Z. Zhu, The Finite Element Method: Its
   Basis and Fundamentals, 7th ed., Butterworth-Heinemann, 2013.
.. [2] J. Nocedal and S. J. Wright, Numerical Optimization, 2nd ed., Springer, 2006,
   doi:10.1007/978-0-387-40065-5.
"""

from typing import Callable, Tuple

import numpy as np
from numpy import ndarray
from scipy.spatial import ConvexHull, cKDTree

__all__ = ["master_domain", "inside_master", "candidate_pairs", "newton_to_master"]


def master_domain(lcoords: ndarray) -> Tuple[ndarray, ndarray]:
    """
    Returns the master domain of a cell type as the half-spaces :math:`A \\xi \\le b`,
    from the master coordinates of its nodes. The domain is the convex hull of the
    nodes, which holds for all cell types of the library.

    Parameters
    ----------
    lcoords: numpy.ndarray
        The master coordinates of the nodes, of shape (nNE,) for 1d cells and
        (nNE, nD) otherwise.

    Returns
    -------
    numpy.ndarray
        The outward unit normals of the faces of the domain, of shape (nF, nD).
    numpy.ndarray
        The offsets of the faces, of shape (nF,).

    Examples
    --------
    >>> import numpy as np
    >>> from sigmaepsilon.mesh.utils.master import master_domain
    >>> A, b = master_domain(np.array([-1.0, 0.0, 1.0]))
    >>> A.tolist(), b.tolist()
    ([[-1.0], [1.0]], [1.0, 1.0])
    """
    lcoords = np.asarray(lcoords, dtype=float)
    if lcoords.ndim == 1:
        return np.array([[-1.0], [1.0]]), np.array([-lcoords.min(), lcoords.max()])
    hull = ConvexHull(lcoords)
    A, b = hull.equations[:, :-1], -hull.equations[:, -1]
    # merge the duplicate facets of the triangulated faces of the hull
    _, i = np.unique(
        np.round(np.hstack([A, b[:, None]]), 12), axis=0, return_index=True
    )
    return A[np.sort(i)], b[np.sort(i)]


def inside_master(xi: ndarray, A: ndarray, b: ndarray, tol: float) -> ndarray:
    """
    Returns a boolean array telling which of the points `xi`, given in master
    coordinates, are in the domain :math:`A \\xi \\le b + tol`.
    """
    xi = np.asarray(xi, dtype=float).reshape(len(xi), A.shape[1])
    return np.all(xi @ A.T <= b + tol, axis=1)


def candidate_pairs(
    x: ndarray, ecoords: ndarray, pad: float
) -> Tuple[ndarray, ndarray]:
    """
    Returns the pairs of points and cells where the point is in the bounding box of
    the cell, enlarged by `pad` times the diagonal of the box. The pairs are sorted
    by point, then by cell.

    Parameters
    ----------
    x: numpy.ndarray
        The points, of shape (nP, nD).
    ecoords: numpy.ndarray
        The coordinates of the nodes of the cells, of shape (nE, nNE, nD).
    pad: float
        The enlargement of the boxes, relative to their diagonals.

    Returns
    -------
    numpy.ndarray
        The indices of the points.
    numpy.ndarray
        The indices of the cells.
    """
    lo, hi = ecoords.min(axis=1), ecoords.max(axis=1)
    size = np.linalg.norm(hi - lo, axis=1)
    lo = lo - (pad * size)[:, None]
    hi = hi + (pad * size)[:, None]
    centers = (lo + hi) / 2
    radius = np.linalg.norm(hi - lo, axis=1).max() / 2
    hits = cKDTree(centers).query_ball_point(x, r=radius * (1 + 1e-12))
    counts = np.array([len(h) for h in hits], dtype=int)
    points = np.repeat(np.arange(len(x)), counts)
    cells = np.concatenate(
        [np.asarray(h, dtype=int) for h in hits] + [np.zeros(0, int)]
    )
    keep = np.all((x[points] >= lo[cells]) & (x[points] <= hi[cells]), axis=1)
    points, cells = points[keep], cells[keep]
    order = np.lexsort((cells, points))
    return points[order], cells[order]


def newton_to_master(
    x: ndarray,
    ecoords: ndarray,
    xi0: ndarray,
    shp: Callable[[ndarray], ndarray],
    dshp: Callable[[ndarray], ndarray],
    *,
    max_iter: int = 20,
    xtol: float = 1e-14,
) -> Tuple[ndarray, ndarray]:
    """
    Finds the master coordinates of points in cells with Newton's method, one
    point per cell.

    Parameters
    ----------
    x: numpy.ndarray
        The points, of shape (nP, nD).
    ecoords: numpy.ndarray
        The coordinates of the nodes of the cell of each point, of shape
        (nP, nNE, nD).
    xi0: numpy.ndarray
        The starting master coordinates, of shape (nP, nDM).
    shp, dshp: Callable
        The shape functions and their derivatives over the master cell, taking an
        array of shape (nP, nDM) and returning arrays of shape (nP, nNE) and
        (nP, nNE, nDM).
    max_iter: int, Optional
        The maximum number of iterations. Default is 20.
    xtol: float, Optional
        The iteration of a point stops when its step is smaller than this.
        Default is 1e-14.

    Returns
    -------
    numpy.ndarray
        The master coordinates, of shape (nP, nDM).
    numpy.ndarray
        The distance of each point from the image of its master coordinates,
        of shape (nP,).
    """
    xi = np.array(xi0, dtype=float)
    active = np.ones(len(x), dtype=bool)
    for _ in range(max_iter):
        if not np.any(active):
            break
        xa, ea, xia = x[active], ecoords[active], xi[active]
        r = xa - np.einsum("pn,pnk->pk", shp(xia), ea)
        J = np.einsum("pnk,pnj->pkj", ea, dshp(xia))
        step = np.einsum("pjk,pk->pj", np.linalg.pinv(J), r)
        xi[active] = xia + step
        ok = np.all(np.isfinite(step), axis=1)
        done = ~ok | (
            np.linalg.norm(step, axis=1) <= xtol * (1 + np.abs(xia).max(axis=1))
        )
        idx = np.nonzero(active)[0]
        xi[idx[~ok]] = np.nan
        active[idx[done]] = False
    dist = np.linalg.norm(
        x - np.einsum("pn,pnk->pk", shp(np.nan_to_num(xi)), ecoords), axis=1
    )
    dist[~np.all(np.isfinite(xi), axis=1)] = np.inf
    return xi, dist
