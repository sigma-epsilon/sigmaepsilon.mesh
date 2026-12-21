"""Deprecated names, see :mod:`sigmaepsilon.mesh.data.meta`."""

from .._deprecation import deprecated_names

__all__ = ["ABCMeta_AkWrapper", "ABC_AkWrapper"]

__getattr__ = deprecated_names(
    __name__,
    {
        "ABCMeta_AkWrapper": ("sigmaepsilon.mesh.data.meta", "DataMeta"),
        "ABC_AkWrapper": ("sigmaepsilon.mesh.data.meta", "ABC_Data"),
    },
)
