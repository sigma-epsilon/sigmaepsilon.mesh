from types import NoneType

from .polydata import PolyData

__all__ = ["LineData"]


class LineData(PolyData):
    """Data class for 1d cells."""

    label = "LineData"

    def plot(self, *, backend: str | NoneType = None, **kwargs):
        """
        Plots the lines, like :meth:`PolyData.plot`. The default backend is PyVista,
        and ``backend="vtk"`` is a name of it too.

        .. versionchanged:: 4.0.0
            The default backend is PyVista instead of Plotly, and the Plotly
            backend is removed.
        """
        if isinstance(backend, str) and backend.lower() == "vtk":
            backend = "pyvista"
        return super().plot(backend=backend, **kwargs)
