import unittest
from unittest import mock

import numpy as np
import pytest

from sigmaepsilon.core.testing import SigmaEpsilonTestCase

from sigmaepsilon.mesh import LineData, PointData
from sigmaepsilon.mesh.cells import L2
from sigmaepsilon.mesh.utils.space import frames_of_lines


class TestLineData(SigmaEpsilonTestCase):
    def setUp(self):
        coords = np.array(
            [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 0]], dtype=float
        )
        topology = np.array([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=int)
        frames = frames_of_lines(coords, topology)

        pd = PointData(coords)
        cd = L2(topology=topology, frames=frames)

        self.mesh: LineData = LineData(pd, cd)

    def test_linedata_plot_with_plotly(self):
        with pytest.warns(DeprecationWarning, match="support of Plotly"):
            self.mesh.plot(backend="plotly")
        with pytest.warns(DeprecationWarning, match="support of Plotly"):
            self.mesh.__plot_plotly__()

    def test_linedata_plot_with_plotly_not_installed(self):
        with mock.patch("sigmaepsilon.mesh.data.linedata.__hasplotly__", False):
            with pytest.warns(DeprecationWarning, match="support of Plotly"):
                with self.assertRaises(ImportError):
                    self.mesh.plot(backend="plotly")

    def test_linedata_plot_with_vtk_means_pyvista(self):
        plotter = self.mesh.plot(backend="vtk", return_plotter=True, off_screen=True)
        assert type(plotter).__module__.startswith("pyvista")

    def test_linedata_plot_uses_pyvista_by_default(self):
        plotter = self.mesh.plot(return_plotter=True, off_screen=True)
        assert type(plotter).__module__.startswith("pyvista")

    def test_linedata_plot_with_pyvista(self):
        self.mesh.plot(backend="pyvista", return_plotter=True)

    def test_linedata_plot_with_matplotlib(self):
        ax = self.mesh.plot(backend="matplotlib")
        assert len(ax.collections) == 1

    def test_linedata_plot_invalid_backend(self):
        with self.assertRaises(ValueError):
            self.mesh.plot(backend="-$_8%")


if __name__ == "__main__":
    unittest.main()
