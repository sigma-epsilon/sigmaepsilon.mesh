"""Deprecated names, see :mod:`sigmaepsilon.mesh.data.meta`."""

from .._deprecation import deprecated_names

__all__ = ["ABCMeta_PolyCell", "ABC_PolyCell"]

__getattr__ = deprecated_names(
    __name__,
    {
        "ABCMeta_PolyCell": ("sigmaepsilon.mesh.data.meta", "DataMeta"),
        "ABC_PolyCell": ("sigmaepsilon.mesh.data.meta", "ABC_Data"),
    },
)
