"""
Helpers for deprecating parts of the public API.

Every deprecation goes through this module, so that all messages name the
replacement, the version that removes the old form and the migration guide.
"""

import os
import sys
import warnings
from importlib import import_module
from types import NoneType
from typing import Any, Callable

__all__ = [
    "MIGRATION_GUIDE",
    "warn_deprecated",
    "deprecated_names",
    "renamed_keyword",
    "DeprecatedClassAttribute",
    "RenamedProperty",
    "warn_change",
    "caller_stacklevel",
    "warn_removed_plotting",
    "called_by_package",
]

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep

MIGRATION_GUIDE = "https://sigmaepsilonmesh.readthedocs.io/en/latest/migration.html"
REMOVED_IN = "4.0"


def warn_deprecated(old: str, new: str | NoneType = None, *, stacklevel: int = 2):
    """
    Warns about a renamed or removed name.

    Parameters
    ----------
    old: str
        The deprecated name.
    new: str, Optional
        The replacement, if there is one.
    stacklevel: int, Optional
        The same as for :func:`warnings.warn`, relative to the caller of this
        function: 1 is the line calling this function, 2 is the caller of that.
        Default is 2.
    """
    replacement = "" if new is None else f", use `{new}`"
    warnings.warn(
        f"`{old}` is deprecated{replacement}; it is removed in {REMOVED_IN}. "
        f"See {MIGRATION_GUIDE}.",
        DeprecationWarning,
        stacklevel=stacklevel + 1,
    )


def warn_change(
    message: str, category: type[Warning] = FutureWarning, *, stacklevel: int = 2
):
    """
    Warns about a use that keeps working in 3.x but changes or raises in 4.0.

    Parameters
    ----------
    message: str
        What changes and what to do instead, without a closing full stop.
    category: type[Warning], Optional
        `FutureWarning` for changes of behaviour, `DeprecationWarning` for old forms
        of the same behaviour. Default is `FutureWarning`.
    stacklevel: int, Optional
        The same as for :func:`warn_deprecated`. Default is 2.
    """
    warnings.warn(
        f"{message}. See {MIGRATION_GUIDE}.", category, stacklevel=stacklevel + 1
    )


def caller_stacklevel() -> int:
    """
    Returns the `stacklevel` for :func:`warn_deprecated` and :func:`warn_change`,
    called by a function of the package, that points at the first frame outside of
    the package, however deep the calls inside the package go.
    """
    level = 1
    frame = sys._getframe(1)
    while frame.f_back is not None and frame.f_code.co_filename.startswith(
        _PACKAGE_DIR
    ):
        frame = frame.f_back
        level += 1
    return level


def called_by_package() -> bool:
    """
    Returns `True` if the function that calls this one was called by the package
    itself, e.g. by a copy that sets the items of a mesh again.
    """
    return sys._getframe(2).f_code.co_filename.startswith(_PACKAGE_DIR)


def warn_removed_plotting(old: str, library: str) -> None:
    """
    Warns about a function of the K3D or Plotly support, which is removed in 4.0, if
    it is called from outside of the package. To be called from that function.

    Parameters
    ----------
    old: str
        The name of the function.
    library: str
        ``"K3D"`` or ``"Plotly"``.
    """
    if sys._getframe(2).f_code.co_filename.startswith(_PACKAGE_DIR):
        return  # e.g. a method that delegates to a function that warns already
    warnings.warn(
        f"`{old}` is deprecated with the support of {library}; it is removed in "
        f"{REMOVED_IN}. Plot with PyVista (`PolyData.pvplot`) or Matplotlib "
        f"instead. See {MIGRATION_GUIDE}.",
        DeprecationWarning,
        stacklevel=caller_stacklevel(),
    )


def deprecated_names(
    module: str, names: dict[str, tuple[str, str]]
) -> Callable[[str], Any]:
    """
    Returns a function to be used as the `__getattr__` of a module, which resolves
    the old names to the new objects and warns.

    Parameters
    ----------
    module: str
        The name of the module with the old names.
    names: dict[str, tuple[str, str]]
        Maps the old names to the module and the name of the new objects. The
        modules are only imported when an old name is used.
    """

    def __getattr__(name: str) -> Any:
        if name not in names:
            raise AttributeError(f"module {module!r} has no attribute {name!r}")
        new_module, new_name = names[name]
        warn_deprecated(f"{module}.{name}", f"{new_module}.{new_name}")
        return getattr(import_module(new_module), new_name)

    return __getattr__


def renamed_keyword(
    instance: Any, old: str, old_value: Any, new: str, new_value: Any
) -> Any:
    """
    Returns the value of a renamed keyword of a constructor, and warns if it was given
    with its old name. To be called from `__init__`.

    Parameters
    ----------
    instance: Any
        The object being created. The warning points at the line that creates it, also
        if a subclass has its own `__init__`.
    old, new: str
        The old and the new name of the keyword.
    old_value, new_value: Any
        The values given with the names, `None` if there isn't any.

    Raises
    ------
    TypeError
        If the value is given with both names.
    """
    if old_value is None:
        return new_value

    if new_value is not None:
        raise TypeError(f"Use '{new}' only, '{old}' is its deprecated name.")

    stacklevel = 2
    frame = sys._getframe(1)
    while (
        frame.f_back is not None
        and frame.f_code.co_name == "__init__"
        and frame.f_locals.get("self") is instance
    ):
        frame = frame.f_back
        stacklevel += 1

    name = type(instance).__name__
    warn_deprecated(f"{name}({old}=...)", f"{name}({new}=...)", stacklevel=stacklevel)
    return old_value


class DeprecatedClassAttribute:
    """
    A renamed attribute of a class. Reading it warns and returns the value of the new
    one.

    Parameters
    ----------
    new: str
        The path of the new attribute, relative to the class.
    """

    def __init__(self, new: str):
        self.new = new

    def __set_name__(self, owner: type, name: str) -> NoneType:
        self.name = name

    def __get__(self, instance: Any, owner: type) -> Any:
        warn_deprecated(f"{owner.__name__}.{self.name}", f"{owner.__name__}.{self.new}")
        value = owner
        for name in self.new.split("."):
            value = getattr(value, name)
        return value


class RenamedProperty:
    """
    A renamed attribute of instances. Reading and assigning it warn, and use the new
    attribute.

    Parameters
    ----------
    new: str
        The name of the new attribute.
    """

    def __init__(self, new: str):
        self.new = new

    def __set_name__(self, owner: type, name: str) -> NoneType:
        self.owner = owner.__name__
        self.name = name

    def __get__(self, instance: Any, owner: type) -> Any:
        if instance is None:
            return self
        warn_deprecated(f"{self.owner}.{self.name}", f"{self.owner}.{self.new}")
        return getattr(instance, self.new)

    def __set__(self, instance: Any, value: Any) -> NoneType:
        # an assignment can pass through the `__setattr__` of the class first
        stacklevel = 2
        frame = sys._getframe(1)
        while frame.f_back is not None and frame.f_code.co_name == "__setattr__":
            frame = frame.f_back
            stacklevel += 1
        old, new = f"{self.owner}.{self.name}", f"{self.owner}.{self.new}"
        warn_deprecated(old, new, stacklevel=stacklevel)
        setattr(instance, self.new, value)
