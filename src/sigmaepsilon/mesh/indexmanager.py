from typing import Union, Iterable, List
from copy import copy

import numpy as np
from numpy import ndarray


class IndexManager:
    """
    Manages an index set by generating and recycling indices.

    An index that is in use is never handed out again until it is recycled.

    Examples
    --------
    >>> from sigmaepsilon.mesh.indexmanager import IndexManager
    >>> im = IndexManager()
    >>> im.generate()
    0
    >>> im.generate(1)
    1
    >>> im.generate(2)
    [2, 3]
    >>> im.recycle(0)
    >>> im.generate(2)
    [0, 4]
    >>> im.generate_np(2)
    array([5, 6])
    >>> im.recycle(5, 6)
    >>> im.generate_np(2)
    array([5, 6])
    >>> im.recycle([5, 6])
    >>> im.generate_np(2)
    array([5, 6])
    """

    def __init__(self, start: int = 0):
        self.queue = []
        self.start = start
        self.next = start

    def generate_np(self, n: int = 1) -> Union[int, ndarray]:
        """
        Generates indices as NumPy arrays.
        """
        if n == 1:
            return self.generate(1)
        else:
            return np.array(self.generate(n))

    def generate(self, n: int = 1) -> Union[int, List[int]]:
        """
        Generates one or more indices.
        """
        nQ = len(self.queue)
        if nQ > 0:
            if n == 1:
                res = self.queue.pop()
            else:
                if nQ >= n:
                    res = self.queue[:n]
                    del self.queue[:n]
                else:
                    res = copy(self.queue)
                    res.extend(range(self.next, self.next + n - nQ))
                    self.queue = []
                    self.next += n - nQ
        else:
            if n == 1:
                res = self.next
            else:
                res = list(range(self.next, self.next + n))
            self.next += n
        return res

    def in_use(self, ids: Iterable[int]) -> ndarray:
        """
        Tells which indices are in use, that is, generated and not recycled.

        Parameters
        ----------
        ids: Iterable[int]
            The indices to check.

        Returns
        -------
        numpy.ndarray
            A 1d boolean array with one value for every item of `ids`.

        Examples
        --------
        >>> from sigmaepsilon.mesh.indexmanager import IndexManager
        >>> im = IndexManager()
        >>> im.generate(3)
        [0, 1, 2]
        >>> im.recycle(1)
        >>> im.in_use([0, 1, 2, 3]).tolist()
        [True, False, True, False]
        """
        ids = np.asarray(ids if isinstance(ids, ndarray) else list(ids))
        generated = (ids >= self.start) & (ids < self.next)
        return generated & ~np.isin(ids, self.queue)

    def recycle(self, *args) -> None:
        """
        Recycles some indices.

        Parameters
        ----------
        *args: int or Iterable[int]
            The indices to recycle. All of them must be in use.

        Raises
        ------
        ValueError
            If an index is not in use, or if it is listed more than once. In this
            case none of the indices are recycled.
        """
        ids = []
        for a in args:
            if isinstance(a, Iterable):
                ids.extend(a)
            else:
                ids.append(a)

        if len(ids) == 0:
            return

        values, counts = np.unique(ids, return_counts=True)

        if np.any(counts > 1):
            raise ValueError(
                f"Indices listed more than once: {values[counts > 1].tolist()}"
            )

        in_use = self.in_use(values)
        if not np.all(in_use):
            raise ValueError(f"Indices not in use: {values[~in_use].tolist()}")

        self.queue.extend(ids)
