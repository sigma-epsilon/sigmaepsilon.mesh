"""
Registries of cell types and container classes, by label.
"""

import warnings
from types import NoneType
from typing import Iterator

from .._deprecation import MIGRATION_GUIDE, REMOVED_IN

__all__ = ["ClassRegistry", "celltypes", "containers"]


class ClassRegistry:
    """
    A registry of classes by their label.

    A class is registered if it defines a `label` in its own body. The label of the
    nearest base class that has one is stored on the class as `base_label`.

    Parameters
    ----------
    kind: str
        What the registry holds, used in messages.

    Examples
    --------
    >>> from sigmaepsilon.mesh.data.registry import celltypes, containers
    >>> import sigmaepsilon.mesh.cells
    >>> celltypes["H8"].__name__
    'H8'
    >>> containers["LineData"].base_label
    'PolyData'
    """

    def __init__(self, kind: str):
        self.kind = kind
        self._classes: dict[str, type] = {}

    def register(self, cls: type) -> NoneType:
        """
        Sets the `base_label` of a class and registers it if it has its own label.

        A class that is defined again, for instance by running a cell of a notebook
        for the second time, replaces the previous one. If the label belongs to a
        different class, a warning is issued and the first class is kept.
        """
        bases = (base.__dict__.get("label") for base in cls.__mro__[1:])
        cls.base_label = next((label for label in bases if label is not None), None)

        label = cls.__dict__.get("label")
        if label is None:
            return

        other = self._classes.get(label)
        if other is not None and (other.__module__, other.__qualname__) != (
            cls.__module__,
            cls.__qualname__,
        ):
            warnings.warn(
                f"The label {label!r} of {cls.__module__}.{cls.__qualname__} already "
                f"belongs to the {self.kind} {other.__module__}.{other.__qualname__}, "
                "the new class is not registered. This is an error from version "
                f"{REMOVED_IN} on. See {MIGRATION_GUIDE}.",
                FutureWarning,
                stacklevel=3,
            )
            return

        self._classes[label] = cls

    def __getitem__(self, label: str) -> type:
        try:
            return self._classes[label]
        except KeyError:
            raise KeyError(f"There is no {self.kind} with the label {label!r}.")

    def __contains__(self, label: str) -> bool:
        return label in self._classes

    def __iter__(self) -> Iterator[str]:
        return iter(self._classes)

    def __len__(self) -> int:
        return len(self._classes)


celltypes = ClassRegistry("cell type")
containers = ClassRegistry("container class")
