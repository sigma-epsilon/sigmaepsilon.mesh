"""
The renderers and presets of the library, registered when the registries of
:mod:`sigmaepsilon.mesh.plotting.registry` are first looked up.
"""

from .presets import register_presets
from .pyvista import PyVistaCells
from .matplotlib import MatplotlibLines, MatplotlibSurfaces

__all__ = [
    "register_presets",
    "PyVistaCells",
    "MatplotlibLines",
    "MatplotlibSurfaces",
]

register_presets()
