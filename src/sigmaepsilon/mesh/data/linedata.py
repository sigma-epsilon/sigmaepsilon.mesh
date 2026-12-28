from types import NoneType

from .polydata import PolyData
from .._deprecation import warn_removed_plotting
from ..config import __hasplotly__

if __hasplotly__:
    from ..plotting.plotly import plot_lines_plotly


__all__ = ["LineData"]


class LineData(PolyData):
    """Data class for 1d cells."""

    label = "LineData"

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

    def plot(self, *, backend: str | NoneType = None, **kwargs):
        """
        Plots the lines, like :meth:`PolyData.plot`. The default backend is PyVista.

        ``backend="plotly"`` plots with Plotly, whose support is deprecated and
        removed in 4.0.

        .. versionchanged:: 4.0.0
            The default backend is PyVista instead of Plotly.
        """
        if isinstance(backend, str) and backend.lower() == "plotly":
            warn_removed_plotting('LineData.plot(backend="plotly")', "Plotly")
            if __hasplotly__:
                return self.__plot_plotly__(**kwargs)
            raise ImportError("You need to install `plotly` for this.")
        if isinstance(backend, str) and backend.lower() == "vtk":
            backend = "pyvista"
        return super().plot(backend=backend, **kwargs)
