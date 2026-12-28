"""
The renderer of PyVista, for the cells of every dimension.
"""

from types import NoneType
from typing import Any

from ...data.blockconfig import Style
from ..registry import Renderer, register_renderer

__all__ = ["PyVistaCells", "pyvista_params"]


def pyvista_params(style: Style, dim: int, has_data: bool = False) -> dict[str, Any]:
    """
    Returns the keyword arguments of :meth:`pyvista.Plotter.add_mesh` for a style and
    for cells of a topological dimension. The colour is left out if the block has
    data to show.

    Example
    -------
    >>> from sigmaepsilon.mesh.data import Style
    >>> from sigmaepsilon.mesh.plotting.renderers.pyvista import pyvista_params
    >>> pyvista_params(Style(color="k", line_width=2.0, tube=True), dim=1)
    {'opacity': 1.0, 'color': 'k', 'line_width': 2.0, 'render_lines_as_tubes': True}
    >>> pyvista_params(Style(edge_width=0.5), dim=3)
    {'opacity': 1.0, 'show_edges': True, 'line_width': 0.5}
    """
    params: dict[str, Any] = {"opacity": style.opacity}
    if style.color is not None and not has_data:
        params["color"] = style.color
    if style.cmap is not None:
        params["cmap"] = style.cmap
    if dim == 1:
        if style.line_width is not None:
            params["line_width"] = style.line_width
        params["render_lines_as_tubes"] = style.tube
    else:
        params["show_edges"] = style.show_edges
        if style.edge_color is not None:
            params["edge_color"] = style.edge_color
        if style.edge_width is not None:
            params["line_width"] = style.edge_width
    if style.point_size is not None:
        params["point_size"] = style.point_size
    params.update(style.backend_options.get("pyvista", {}))
    return params


@register_renderer("pyvista", dim=1)
@register_renderer("pyvista", dim=2)
@register_renderer("pyvista", dim=3)
class PyVistaCells(Renderer):
    """
    Draws the cells of a block with PyVista, on a :class:`pyvista.Plotter`.

    The keyword arguments of the call are passed to
    :meth:`pyvista.Plotter.add_mesh`, after the translated style.
    """

    def render(
        self,
        block: Any,
        style: Style,
        figure: Any,
        *,
        dataset: Any = None,
        has_data: bool = False,
        **kwargs,
    ) -> NoneType:
        """
        Adds the cells of `block` to the plotter `figure`. `dataset` is the block as
        a PyVista dataset, made from the block if not given, and `has_data` says
        whether it holds data to show.
        """
        if dataset is None:
            # pylint: disable=import-outside-toplevel
            from ...io.to_pyvista import block_datasets

            dataset = block_datasets(block)[0]
        dim = block.celldata.Geometry.number_of_spatial_dimensions
        params = pyvista_params(style, dim, has_data)
        params.update(kwargs)
        figure.add_mesh(dataset, **params)
