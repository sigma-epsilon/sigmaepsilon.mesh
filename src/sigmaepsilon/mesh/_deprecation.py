"""
Helpers for deprecating parts of the public API.

Every deprecation goes through this module, so that all messages name the
replacement, the version that removes the old form and the migration guide.
"""

import warnings
from importlib import import_module
from types import NoneType
from typing import Any, Callable

__all__ = ["MIGRATION_GUIDE", "warn_deprecated", "deprecated_names"]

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
