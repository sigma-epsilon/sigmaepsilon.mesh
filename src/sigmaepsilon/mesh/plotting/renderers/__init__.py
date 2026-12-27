"""
The renderers and presets of the library, registered when the registries of
:mod:`sigmaepsilon.mesh.plotting.registry` are first looked up.
"""

from .presets import register_presets

__all__ = ["register_presets"]

register_presets()
