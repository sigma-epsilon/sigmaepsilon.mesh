"""
Plotting with the backends of the library and their renderers (P6.5), with the
example of §3.10 of the data model proposal.
"""

from copy import deepcopy

import matplotlib
import numpy as np
import pytest
from matplotlib.collections import LineCollection, PolyCollection

from sigmaepsilon.mesh import CartesianFrame, LineData, PointData, PolyData
from sigmaepsilon.mesh.cells import H8, L2, L3, Q4, Q9, T3
from sigmaepsilon.mesh.data import Style
from sigmaepsilon.mesh.grid import grid
from sigmaepsilon.mesh.plotting import mplplot, registry
from sigmaepsilon.mesh.plotting.registry import (
    Backend,
    blocks_to_draw,
    choose_backend,
    find_renderer,
    presets,
    register_backend,
)

matplotlib.use("agg")


@pytest.fixture(autouse=True)
def session_registries(monkeypatch):
    registry._load_plugins()
    monkeypatch.setattr(registry, "_backends", dict(registry._backends))
    monkeypatch.setattr(registry, "_renderers", deepcopy(registry._renderers))
    monkeypatch.setattr(registry, "_presets", deepcopy(registry._presets))
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


def without(monkeypatch, name: str):
    old = registry._backends[name]
    monkeypatch.setitem(
        registry._backends,
        name,
        Backend(name=name, available=False, install=old.install, driver=old.driver),
    )


@pytest.fixture
def mesh() -> PolyData:
    """The mesh of the example of §3.10: solids, and nested line blocks."""
    coords, topo = grid(size=(1, 1, 1), shape=(2, 2, 2), eshape="H8")
    frame = CartesianFrame(dim=3)
    mesh = PolyData(pointdata=PointData(x=coords, frame=frame))
    mesh["Solids"] = PolyData(celldata=H8(topology=topo, frames=frame))
    mesh["Frame"] = LineData()
    mesh["Frame", "Columns"] = LineData()
    mesh["Frame", "Columns", "Main"] = LineData(
        celldata=L2(topology=topo[:, :2], frames=frame)
    )
    mesh["Frame", "Columns", "Braces"] = LineData(
        celldata=L2(topology=topo[:, 2:4], frames=frame)
    )
    mesh["Frame", "Beams"] = LineData(celldata=L2(topology=topo[:, 4:6], frames=frame))
    return mesh


@pytest.fixture
def plate() -> PolyData:
    coords, topo = grid(size=(2, 1), shape=(4, 2), eshape="Q4")
    mesh = PolyData(PointData(x=coords))
    mesh["plate"] = PolyData(Q4(topology=topo))
    mesh["edge"] = LineData(L2(topology=topo[:, :2]))
    return mesh


class TestChooseBackend:
    def test_pyvista_is_the_default(self, mesh: PolyData):
        assert choose_backend(mesh).name == "pyvista"
        plotter = mesh.plot(return_plotter=True, off_screen=True)
        assert type(plotter).__module__.startswith("pyvista")
        plotter = mesh["Frame"].plot(return_plotter=True, off_screen=True)
        assert type(plotter).__module__.startswith("pyvista")

    def test_matplotlib_without_pyvista_warns(self, plate: PolyData, monkeypatch):
        without(monkeypatch, "pyvista")
        with pytest.warns(UserWarning, match="PyVista isn't installed"):
            assert choose_backend(plate).name == "matplotlib"
        with pytest.warns(UserWarning, match="PyVista isn't installed"):
            ax = plate.plot()
        assert len(ax.collections) == 2

    def test_3d_cells_without_pyvista_raise(self, mesh: PolyData, monkeypatch):
        without(monkeypatch, "pyvista")
        with pytest.raises(ImportError, match="pip install pyvista"):
            mesh.plot()

    def test_named_backend_that_is_not_installed(self, plate: PolyData, monkeypatch):
        without(monkeypatch, "matplotlib")
        with pytest.raises(ImportError, match="pip install matplotlib"):
            plate.plot(backend="matplotlib")

    def test_unknown_backend(self, plate: PolyData):
        with pytest.raises(ValueError, match="no plotting backend 'plotly'"):
            plate.plot(backend="plotly")

    def test_backend_without_driver(self, plate: PolyData):
        register_backend("svg", available=True, install="svgwrite")
        with pytest.raises(NotImplementedError, match="no driver"):
            plate.plot(backend="svg", skip_unsupported=True)


class TestUnsupported:
    def test_matplotlib_raises_for_3d_cells(self, mesh: PolyData):
        with pytest.raises(ValueError, match=r"\['Solids'\] \(H8\)"):
            mesh.plot(backend="matplotlib")

    def test_skip_unsupported(self, mesh: PolyData):
        ax = mesh.plot(backend="matplotlib", skip_unsupported=True)
        assert len(ax.collections) == 3
        assert ax.name == "3d"

    def test_pyvista(self, mesh: PolyData, monkeypatch):
        del registry._renderers["pyvista"][("dim", 3)]
        assert [b.address for b in blocks_to_draw(mesh, "pyvista", True)] == [
            ["Frame", "Columns", "Main"],
            ["Frame", "Columns", "Braces"],
            ["Frame", "Beams"],
        ]
        with pytest.raises(ValueError, match="pyvista backend can't draw"):
            mesh.pvplot(return_plotter=True, off_screen=True)
        mesh.pvplot(return_plotter=True, off_screen=True, skip_unsupported=True)

    def test_renderer_makes_the_dataset(self, plate: PolyData):
        import pyvista as pv

        block = next(plate.cellblocks(inclusive=True))
        plotter = pv.Plotter(off_screen=True)
        find_renderer("pyvista", type(block.celldata))().render(block, Style(), plotter)
        assert len(plotter.renderer.actors) == 1
        plotter.close()


class TestMatplotlib:
    def test_example_of_the_proposal(self, mesh: PolyData):
        f = mesh["Frame"]
        f.config.style.color = "navy"
        f.config.backend_styles["matplotlib"] = Style(line_width=0.8)
        f["Columns"].config.backend_styles["matplotlib"] = Style(line_width=2.0)
        f["Columns"]["Braces"].config.style.color = "gray"

        ax = f.plot(backend="matplotlib")
        main, braces, beams = ax.collections
        assert [c.get_linewidths()[0] for c in (main, braces, beams)] == [2.0, 2.0, 0.8]
        rgba = matplotlib.colors.to_rgba
        assert tuple(main.get_colors()[0]) == rgba("navy")
        assert tuple(braces.get_colors()[0]) == rgba("gray")
        assert tuple(beams.get_colors()[0]) == rgba("navy")

    def test_preset_for_lines(self, plate: PolyData):
        presets("matplotlib", dim=1).line_width = 1.0
        ax = plate["edge"].plot(backend="matplotlib")
        (lines,) = ax.collections
        assert isinstance(lines, LineCollection)
        assert lines.get_linewidths()[0] == 1.0
        assert tuple(lines.get_colors()[0]) == matplotlib.colors.to_rgba("k")

    def test_2d_axes_for_a_plane_mesh(self, plate: PolyData):
        ax = plate.plot(backend="matplotlib")
        assert ax.name == "rectilinear"
        surfaces, lines = ax.collections
        assert isinstance(surfaces, PolyCollection)
        assert len(surfaces.get_paths()) == 8
        assert ax.get_aspect() == 1.0

    def test_surface_style(self, plate: PolyData):
        block = plate["plate"]
        block.config.style.color = "red"
        block.config.style.opacity = 0.5
        block.config.style.edge_color = "blue"
        block.config.style.edge_width = 2.0
        ax = mplplot(block)
        (surfaces,) = ax.collections
        rgba = matplotlib.colors.to_rgba
        assert tuple(surfaces.get_facecolors()[0]) == rgba("red", 0.5)
        assert tuple(surfaces.get_edgecolors()[0]) == rgba("blue", 0.5)
        assert surfaces.get_linewidths()[0] == 2.0

        block.config.style.show_edges = False
        (surfaces,) = mplplot(block).collections
        assert len(surfaces.get_edgecolors()) == 0

    def test_invisible_blocks_are_left_out(self, plate: PolyData):
        plate["edge"].config.style.visible = False
        assert len(plate.plot(backend="matplotlib").collections) == 1

    def test_scalars_of_cells(self, plate: PolyData):
        plate["plate"].celldata["stress"] = np.arange(8, dtype=float)
        ax = plate.plot(backend="matplotlib", scalars="stress", cmap="jet")
        surfaces, lines = ax.collections
        assert np.allclose(surfaces.get_array(), np.arange(8))
        assert surfaces.get_cmap().name == "jet"
        assert lines.get_array() is None

    def test_line_scalars(self, plate: PolyData):
        plate["edge"].celldata["force"] = np.arange(8, dtype=float)
        plate["edge"].config.style.cmap = "viridis"
        (lines,) = mplplot(plate["edge"], scalars="force").collections
        assert np.allclose(lines.get_array(), np.arange(8))
        assert lines.get_cmap().name == "viridis"

    def test_backend_options_and_keywords(self, plate: PolyData):
        plate["plate"].config.style.backend_options["matplotlib"] = {"hatch": "//"}
        plate["plate"].config.style.backend_options["pyvista"] = {"specular": 1.0}
        ax = plate.plot(backend="matplotlib", zorder=5)
        surfaces, lines = ax.collections
        assert surfaces.get_hatch() == "//"
        assert surfaces.get_zorder() == lines.get_zorder() == 5

    def test_named_style(self, plate: PolyData):
        plate.config.named_styles["print"] = Style(color="black")
        (surfaces,) = mplplot(plate["plate"], style="print").collections
        assert tuple(surfaces.get_facecolors()[0]) == matplotlib.colors.to_rgba("black")
        with pytest.raises(KeyError, match="named style 'draft'"):
            mplplot(plate, style="draft")

    def test_existing_axes(self, plate: PolyData):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        assert plate.plot(backend="matplotlib", ax=ax) is ax
        plt.close(fig)

    def test_3d_space(self, mesh: PolyData):
        ax = mesh["Frame"].plot(backend="matplotlib", figsize=(4, 4))
        assert ax.name == "3d"
        assert ax.get_xlim() == (0.0, 1.0)

    def test_surfaces_in_3d_space(self):
        coords = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 1], [0, 1, 1]], dtype=float)
        mesh = PolyData(PointData(x=coords), T3(topology=np.array([[0, 1, 2], [0, 2, 3]])))
        ax = mesh.plot(backend="matplotlib")
        assert ax.name == "3d"
        assert len(ax.collections) == 1

    def test_empty_mesh(self):
        ax = PolyData().plot(backend="matplotlib")
        assert len(ax.collections) == 0

    @pytest.mark.parametrize("celltype, eshape", [(Q9, "Q9")])
    def test_higher_order_cells(self, celltype, eshape):
        coords, topo = grid(size=(2, 1), shape=(2, 1), eshape=eshape)
        mesh = PolyData(PointData(x=coords), celltype(topology=topo))
        (surfaces,) = mesh.plot(backend="matplotlib").collections
        # the outline of a Q9 has its 8 boundary nodes, and is closed
        assert len(surfaces.get_paths()[0].vertices) in (8, 9)

    def test_quadratic_lines(self):
        # the middle node of an L3 is its second node
        coords = np.array([[0, 0, 0], [1, 1, 0], [2, 0, 0]], dtype=float)
        mesh = LineData(PointData(x=coords), L3(topology=np.array([[0, 1, 2]])))
        (lines,) = mesh.plot(backend="matplotlib").collections
        assert np.allclose(lines.get_segments()[0], [[0, 0], [1, 1], [2, 0]])
