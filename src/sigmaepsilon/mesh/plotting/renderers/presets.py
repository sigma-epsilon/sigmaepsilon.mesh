"""
The presets of the library: the defaults of the backends for 1D, 2D and 3D cells
that differ from the defaults of :class:`~sigmaepsilon.mesh.data.blockconfig.Style`.

In PyVista, lines are black tubes with a width in pixels, as the defaults of
``LineData`` were before 4.0. In matplotlib, which measures widths in points, lines
are black and 1.5 points wide.
"""

from types import NoneType

from ...data.blockconfig import Style
from ..registry import register_preset

__all__ = ["register_presets"]


def register_presets() -> NoneType:
    """Registers the presets of the library, replacing any changes made to them."""
    register_preset("pyvista", dim=1, style=Style(color="k", line_width=10, tube=True))
    register_preset("matplotlib", dim=1, style=Style(color="k", line_width=1.5))
