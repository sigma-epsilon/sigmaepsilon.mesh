from types import NoneType

from .polydata import PolyData
from .._deprecation import caller_stacklevel, warn_change, warn_removed_plotting
from ..config import __hasplotly__

if __hasplotly__:
    from ..plotting.plotly import plot_lines_plotly


__all__ = ["LineData"]


class LineData(PolyData):
    """Data class for 1d cells."""

    label = "LineData"

    def _init_config_(self):
        super()._init_config_()
        key = self.__class__._pv_config_key_
        self.config[key]["color"] = "k"
        self.config[key]["line_width"] = 10
        self.config[key]["render_lines_as_tubes"] = True

    def __plot_plotly__(self, *, scalars=None, fig=None, **kwargs):
        """
        Plots collections of lines and data provided on the nodes using `plotly`.

        Returns the figure object.
        """
        warn_removed_plotting("LineData.__plot_plotly__", "Plotly")
        coords = self.coords()
        topo = self._local_topology_().to_numpy()
        kwargs.update(dict(scalars=scalars, fig=fig))
        return plot_lines_plotly(coords, topo, **kwargs)

    def plot(self, *args, backend: str | NoneType = None, **kwargs):
        """
        Plots the mesh with or without data, using multiple possible backends.

        Parameters
        ----------
        backend: str, Optional
            The backend to use. Possible options are `plotly` and `vtk`
            (`vtk` is being managed through `PyVista`) at the moment.
            Default is 'plotly'. The support of Plotly is deprecated: without a
            backend, a `FutureWarning` says that the default becomes PyVista in 4.0.

        """
        if backend is None:
            warn_change(
                "`LineData.plot` plots with Plotly by default; from 4.0 on the support "
                "of Plotly is removed and the default backend is PyVista. Pass "
                '`backend="pyvista"` to plot with PyVista now',
                FutureWarning,
                stacklevel=caller_stacklevel(),
            )
            backend = "plotly"
        elif backend.lower() == "plotly":
            warn_removed_plotting('LineData.plot(backend="plotly")', "Plotly")
        if backend.lower() in ["vtk", "pyvista"]:
            return self.pvplot(*args, **kwargs)
        elif backend.lower() == "plotly":
            if __hasplotly__:
                return self.__plot_plotly__(*args, **kwargs)
            else:
                msg = "You need to install `plotly` for this."
                raise ImportError(msg)
        else:
            msg = "No implementation for backend '{}'".format(backend)
            raise NotImplementedError(msg)
