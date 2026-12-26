"""
Storage of the frames of a cell block.

The frames of the cells of a block are kept in one of three forms, and none of them
is expanded to one set of axes per cell unless the cells have their own:

- **shared:** one set of axes for all cells, of shape ``(d, d)``,
- **per cell:** stacked axes of shape ``(nE, d, d)``,
- **indexed:** ``k`` distinct sets of axes of shape ``(k, d, d)``, and an integer
  index per cell that says which of them a cell has, e.g. 10⁵ beams with 3
  orientations.

The rows of a set of axes are the local axes, given in the ambient frame. A
:class:`FrameStorage` is immutable: its arrays are read-only, and the views it
returns can't be written either.
"""

from typing import Any, Literal

import numpy as np
from numpy import ndarray
from sigmaepsilon.math.linalg import ReferenceFrame

__all__ = ["FrameStorage"]

Form = Literal["shared", "per_cell", "indexed"]


def _frozen(array: ndarray) -> ndarray:
    array.flags.writeable = False
    return array


class FrameStorage:
    """
    The frames of the cells of a block, in one of three forms.

    Parameters
    ----------
    axes: numpy.ndarray
        The axes, of shape ``(d, d)`` for the shared form, ``(nE, d, d)`` for the
        per-cell form, or ``(k, d, d)`` for the indexed form.
    n: int
        The number of cells.
    index: numpy.ndarray, Optional
        For the indexed form, the index into `axes` of every cell, of shape ``(nE,)``.

    Examples
    --------
    Three orientations for six beams, stored once each:

    >>> import numpy as np
    >>> from sigmaepsilon.mesh.data.frames import FrameStorage
    >>> axes = np.stack([np.eye(3), np.eye(3)[[1, 2, 0]], np.eye(3)[[2, 0, 1]]])
    >>> frames = FrameStorage(axes, 6, index=np.arange(6) % 3)
    >>> frames.form
    'indexed'
    >>> frames.expand().shape
    (6, 3, 3)
    >>> bool(np.all(frames.expand()[4] == axes[1]))
    True

    """

    __slots__ = ("_axes", "_index", "_n")

    def __init__(self, axes: Any, n: int, *, index: Any = None):
        axes = np.array(axes, dtype=float)
        n = int(n)
        if n < 0:
            raise ValueError(f"the number of cells must not be negative, got {n}")
        if axes.ndim not in (2, 3) or axes.shape[-1] != axes.shape[-2]:
            raise ValueError(
                "frames must be given as square matrices of shape (d, d) or "
                f"(n, d, d), got an array of shape {axes.shape}"
            )
        if not np.all(np.isfinite(axes)):
            raise ValueError("the axes of the frames must be finite numbers")

        if index is not None:
            index = np.array(index)
            if axes.ndim == 2:
                axes = axes[None]
            if index.ndim != 1 or len(index) != n:
                raise ValueError(
                    f"'frame_index' must have one entry for each of the {n} cells, "
                    f"got an array of shape {index.shape}"
                )
            if len(index) and not np.issubdtype(index.dtype, np.integer):
                raise TypeError(
                    f"'frame_index' must hold integers, got {index.dtype} values"
                )
            index = index.astype(np.int64)
            if len(index) and (index.min() < 0 or index.max() >= len(axes)):
                raise ValueError(
                    f"'frame_index' must be in the range [0, {len(axes)}) of the "
                    f"{len(axes)} frames given"
                )
            index = _frozen(index)
        elif axes.ndim == 3:
            if len(axes) == 1:
                axes = axes[0]
            elif len(axes) != n:
                raise ValueError(f"Expected one frame or {n} frames, got {len(axes)}.")

        self._axes = _frozen(axes)
        self._index = index
        self._n = n

    @classmethod
    def from_value(cls, value: Any, n: int, *, index: Any = None) -> "FrameStorage":
        """
        Returns the storage of frames given as a frame object, an array of axes or a
        storage.
        """
        if isinstance(value, FrameStorage):
            if index is not None:
                raise TypeError("'frame_index' can't be given with a FrameStorage")
            if value.n_items != n:
                raise ValueError(
                    f"Expected frames for {n} cells, got frames for {value.n_items}."
                )
            return value
        if isinstance(value, ReferenceFrame):
            value = value.show()
        elif not isinstance(value, ndarray):
            raise TypeError(f"Expected ndarray or ReferenceFrame, got {type(value)}.")
        return cls(value, n, index=index)

    @property
    def form(self) -> Form:
        """The form of the storage: ``"shared"``, ``"per_cell"`` or ``"indexed"``."""
        if self._index is not None:
            return "indexed"
        return "shared" if self._axes.ndim == 2 else "per_cell"

    @property
    def n_items(self) -> int:
        """The number of cells."""
        return self._n

    @property
    def dim(self) -> int:
        """The number of axes of a frame."""
        return self._axes.shape[-1]

    @property
    def axes(self) -> ndarray:
        """
        The stored axes, read-only: ``(d, d)`` for the shared form, ``(nE, d, d)``
        for the per-cell form and ``(k, d, d)`` for the indexed form.
        """
        return self._axes

    @property
    def index(self) -> ndarray | None:
        """The index of every cell into :attr:`axes` for the indexed form, or None."""
        return self._index

    @property
    def nbytes(self) -> int:
        """The memory of the stored arrays, in bytes."""
        index = 0 if self._index is None else self._index.nbytes
        return self._axes.nbytes + index

    def expand(self) -> ndarray:
        """
        Returns the axes of every cell as a read-only array of shape ``(nE, d, d)``.
        The shared and the per-cell forms return views without copying, the indexed
        form a new array.
        """
        form = self.form
        if form == "shared":
            return np.broadcast_to(self._axes, (self._n,) + self._axes.shape)
        if form == "per_cell":
            return self._axes.view()
        return _frozen(self._axes[self._index])

    def axis(self, i: int) -> ndarray:
        """
        Returns the i-th local axis of every cell, as a read-only array of shape
        ``(nE, d)``, without expanding the frames.
        """
        form = self.form
        if form == "shared":
            return np.broadcast_to(self._axes[i], (self._n, self.dim))
        if form == "per_cell":
            return self._axes[:, i, :]
        return _frozen(self._axes[:, i, :][self._index])

    def take(self, indices: Any) -> "FrameStorage":
        """Returns the frames of some of the cells, in the same form."""
        indices = np.arange(self._n)[indices]
        n = len(indices)
        form = self.form
        if form == "shared":
            return type(self)(self._axes, n)
        if form == "per_cell":
            return type(self)(self._axes[indices], n)
        return type(self)(self._axes, n, index=self._index[indices])

    def __len__(self) -> int:
        return self._n

    def __repr__(self) -> str:
        return (
            f"FrameStorage(form={self.form!r}, n={self._n}, "
            f"axes={self._axes.shape})"
        )

    def __getstate__(self) -> dict[str, Any]:
        return {"axes": self._axes, "index": self._index, "n": self._n}

    def __setstate__(self, state: dict[str, Any]) -> None:
        # unpickled arrays are writeable again
        index = state["index"]
        self._axes = _frozen(np.array(state["axes"]))
        self._index = None if index is None else _frozen(np.array(index))
        self._n = state["n"]

    def __deepcopy__(self, memo: dict) -> "FrameStorage":
        # immutable, so it can be shared
        return self
