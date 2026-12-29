"""
Helpers for deprecating parts of the public API.

Every deprecation goes through this module, so that all messages name the
replacement, the version that removes the old form and the migration guide.
"""

import os
import sys
import warnings
from types import NoneType

__all__ = [
    "MIGRATION_GUIDE",
    "warn_deprecated",
    "warn_change",
    "caller_stacklevel",
    "reject_removed_keywords",
]

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep

MIGRATION_GUIDE = "https://sigmaepsilonmesh.readthedocs.io/en/latest/migration.html"
REMOVED_IN = "5.0"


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
    Warns about a use that keeps working for now but changes or raises in the next
    major version.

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


def reject_removed_keywords(
    owner: str, kwargs: dict, removed: dict[str, str | NoneType]
) -> NoneType:
    """
    Raises `TypeError` for a keyword of a constructor that was removed in 4.0, which
    would otherwise end up among the keywords the constructor stores as fields or
    items.

    Parameters
    ----------
    owner: str
        The name of the class.
    kwargs: dict
        The keywords of the call.
    removed: dict[str, str | None]
        Maps the removed keywords to their replacements, None if there is none.

    Examples
    --------
    >>> from sigmaepsilon.mesh._deprecation import reject_removed_keywords
    >>> reject_removed_keywords("PointData", {"coords": None}, {"coords": "x"})
    Traceback (most recent call last):
    ...
    TypeError: `PointData(coords=...)` was removed in 4.0, use `x`. See https://sigmaepsilonmesh.readthedocs.io/en/latest/migration.html.
    """
    for name, new in removed.items():
        if name in kwargs:
            replacement = "" if new is None else f", use `{new}`"
            raise TypeError(
                f"`{owner}({name}=...)` was removed in 4.0{replacement}. "
                f"See {MIGRATION_GUIDE}."
            )
