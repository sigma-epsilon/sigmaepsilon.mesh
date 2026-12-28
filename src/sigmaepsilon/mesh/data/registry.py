"""
Registries of cell types and container classes, by label.

A saved mesh records the label of the class of every block and every cell block,
with the labels of its bases (:func:`label_chain`). On load, a label that isn't
registered makes the registries import the modules named by the entry points of the
group :data:`ENTRY_POINT_GROUP`, once per session: a package registers its classes
by defining them in such a module. In its ``pyproject.toml``:

.. code-block:: toml

    [project.entry-points."sigmaepsilon.mesh.classes"]
    fem = "sigmaepsilon.solid.fem.classes"
"""

import warnings
from collections.abc import Sequence
from importlib.metadata import entry_points
from types import NoneType
from typing import Iterator

from .._deprecation import MIGRATION_GUIDE, REMOVED_IN

__all__ = [
    "ClassRegistry",
    "celltypes",
    "containers",
    "label_chain",
    "load_entry_points",
    "ENTRY_POINT_GROUP",
]

# the group of the entry points that name the modules that define classes
ENTRY_POINT_GROUP = "sigmaepsilon.mesh.classes"

_state = {"entry_points_loaded": False}


def load_entry_points() -> NoneType:
    """
    Imports the modules named by the entry points of the group
    :data:`ENTRY_POINT_GROUP`, which register their classes when they are imported.
    Runs once per session; a module that fails to load gives a warning.
    """
    if _state["entry_points_loaded"]:
        return
    _state["entry_points_loaded"] = True
    for entry_point in entry_points(group=ENTRY_POINT_GROUP):
        try:
            entry_point.load()
        except Exception as e:  # pylint: disable=broad-exception-caught
            warnings.warn(
                f"The classes of the entry point {entry_point.name!r} "
                f"({entry_point.value}) couldn't be loaded: {e!r}",
                RuntimeWarning,
                stacklevel=3,
            )


def label_chain(cls: type) -> list[str]:
    """
    Returns the labels of a class and of its bases, nearest first: the labels the
    classes of its method resolution order define in their own bodies.

    Examples
    --------
    >>> from sigmaepsilon.mesh import LineData
    >>> from sigmaepsilon.mesh.data.registry import label_chain
    >>> label_chain(LineData)
    ['LineData', 'PolyData']
    """
    labels = (c.__dict__.get("label") for c in cls.__mro__)
    return list(dict.fromkeys(label for label in labels if label is not None))


def _in_this_package(cls: type) -> bool:
    return cls.__module__.split(".")[:2] == ["sigmaepsilon", "mesh"]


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

    def lookup(
        self, labels: Sequence[str], *, base: bool = False
    ) -> tuple[type, str] | NoneType:
        """
        Returns the class of the first label of a chain that is registered, and that
        label, or None if there is none. The chain is the label of a saved class and
        the labels of its bases, see :func:`label_chain`.

        Parameters
        ----------
        labels: Sequence[str]
            The labels, nearest first.
        base: bool, Optional
            If True, only the classes of `sigmaepsilon.mesh` are considered and no
            entry point is read. Otherwise the entry points are read if the first
            label isn't registered. Default is False.
        """
        if not labels:
            return None
        if not base and labels[0] not in self._classes:
            load_entry_points()
        for label in labels:
            cls = self._classes.get(label)
            if cls is not None and (not base or _in_this_package(cls)):
                return cls, label
        return None


celltypes = ClassRegistry("cell type")
containers = ClassRegistry("container class")
