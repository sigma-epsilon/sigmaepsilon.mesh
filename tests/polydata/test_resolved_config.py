"""
The configuration of the blocks of a mesh and its resolution (P6.2 and P6.3), with
the example of §3.6 of the data model proposal.
"""

import pickle

import numpy as np
import pytest
from pydantic import Field, ValidationError

from sigmaepsilon.mesh import CartesianFrame, LineData, PointData, PolyData
from sigmaepsilon.mesh.cells import H8, L2
from sigmaepsilon.mesh.data import Attrs, BlockConfig, Style
from sigmaepsilon.mesh.grid import grid
from sigmaepsilon.mesh.plotting import registry
from sigmaepsilon.mesh.plotting.registry import presets


class BeamStyle(Style):
    show_section: bool = False


class BeamConfig(BlockConfig):
    style: BeamStyle = Field(default_factory=BeamStyle)
    backend_styles: dict[str, BeamStyle] = Field(default_factory=dict)
    named_styles: dict[str, BeamStyle] = Field(default_factory=dict)


class BeamMesh(LineData):
    label = "ResolvedConfigBeamMesh"
    config_class = BeamConfig


@pytest.fixture
def mesh() -> PolyData:
    coords, topo = grid(size=(1, 1, 1), shape=(2, 2, 2), eshape="H8")
    frame = CartesianFrame(dim=3)
    mesh = PolyData(pointdata=PointData(x=coords, frame=frame))
    mesh["A", "Solids"] = PolyData(celldata=H8(topology=topo, frames=frame))
    mesh["A", "Beams"] = LineData(celldata=L2(topology=topo[:, :2], frames=frame))
    return mesh


@pytest.fixture
def session_presets(monkeypatch):
    """Changes of the presets stay in the test."""
    from copy import deepcopy

    registry._load_plugins()
    monkeypatch.setattr(registry, "_presets", deepcopy(registry._presets))


class TestConfig:
    def test_every_block_has_its_own(self, mesh: PolyData):
        assert isinstance(mesh.config, BlockConfig)
        assert mesh.config is not mesh["A"].config
        assert mesh["A", "Beams"].config.local_values() == {}

    def test_config_class(self):
        assert isinstance(BeamMesh().config, BeamConfig)
        assert isinstance(BeamMesh().config.style, BeamStyle)

    def test_set(self, mesh: PolyData):
        mesh.config = {"attrs": {"material": "steel"}}
        assert mesh.config.attrs.material == "steel"
        beams = BeamMesh()
        beams.config = mesh.config
        assert isinstance(beams.config, BeamConfig)
        assert beams.config.local_values() == {"attrs": {"material": "steel"}}
        config = BlockConfig()
        mesh.config = config
        assert mesh.config is config
        with pytest.raises(ValidationError):
            mesh.config = {"style": {"colour": "red"}}

    def test_copies_and_pickles(self, mesh: PolyData):
        mesh["A"].config.attrs.material = "steel"
        mesh["A", "Beams"].config.style.color = "blue"
        for result in (mesh.copy(), mesh.deepcopy(), pickle.loads(pickle.dumps(mesh))):
            assert result["A"].config.attrs.material == "steel"
            assert result["A", "Beams"].config.style.color == "blue"
            result["A", "Beams"].config.style.color = "red"
            assert mesh["A", "Beams"].config.style.color == "blue"

    def test_configuration_of_3x_is_dropped_on_load(self, mesh: PolyData):
        from sigmaepsilon.deepdict import DeepDict

        state = mesh.__getstate__()
        state["attributes"]["_config"] = DeepDict({"pv": {"default": {}}})
        result = PolyData.__new__(PolyData)
        result.__setstate__(state)
        assert isinstance(result.config, BlockConfig)
        assert result.config.local_values() == {}


class TestAttributes:
    def test_example(self, mesh: PolyData):
        mesh["A"].config.attrs.material = "steel"
        mesh["A"].config.attrs.name = "portal"
        solids = mesh["A"]["Solids"]
        assert solids.config.attrs.model_fields_set == set()
        assert solids.resolved_attrs().material == "steel"
        assert solids.resolved_attrs().name is None
        solids.config.attrs.material = None
        assert solids.resolved_attrs().material is None

    def test_undeclared_keys_do_not_cascade(self, mesh: PolyData):
        mesh.config.attrs.load_case = "dead"
        assert mesh.resolved_attrs().load_case == "dead"
        assert mesh["A"].resolved_attrs().get("load_case") is None

    def test_the_nearest_block_wins(self, mesh: PolyData):
        mesh.config.attrs.t = 0.02
        mesh["A"].config.attrs.t = 0.01
        assert mesh["A", "Solids"].resolved_attrs().t == 0.01
        mesh["A"].config.attrs.unset("t")
        assert mesh["A", "Solids"].resolved_attrs().t == 0.02

    def test_a_subclass_cascades_its_own_attributes(self, mesh: PolyData):
        from typing import Annotated

        from sigmaepsilon.mesh.data import Cascade

        class FemAttrs(Attrs):
            quadrature: Annotated[str | None, Cascade()] = None

        class FemConfig(BlockConfig):
            attrs: FemAttrs = Field(default_factory=FemAttrs)

        class FemMesh(PolyData):
            label = "ResolvedConfigFemMesh"
            config_class = FemConfig

        root = FemMesh()
        root.config.attrs.quadrature = "full"
        root["plain"] = PolyData()
        root["plain", "fem"] = FemMesh()
        root["plain"].config.attrs.quadrature = "reduced"  # not declared: no cascade
        assert root["plain", "fem"].resolved_attrs().quadrature == "full"
        assert isinstance(root["plain", "fem"].resolved_attrs(), FemAttrs)

    def test_resolved_attrs_are_a_copy(self, mesh: PolyData):
        mesh.config.attrs.material = "steel"
        attrs = mesh["A"].resolved_attrs()
        attrs.material = "timber"
        assert mesh.config.attrs.material == "steel"
        assert mesh["A"].config.attrs.local_values() == {}


class TestStyle:
    def test_example(self, mesh: PolyData):
        mesh.config.style.opacity = 0.5
        mesh["A"].config.style.color = "red"
        lines = mesh["A"]["Beams"]
        assert mesh["A"]["Solids"].resolved_style().color == "red"
        assert lines.resolved_style().color == "red"  # before the preset
        assert lines.resolved_style().opacity == 0.5
        lines.config.style.color = "blue"
        assert lines.resolved_style().color == "blue"

        mesh["A"].config.backend_styles["matplotlib"] = Style(line_width=1.0)
        assert lines.resolved_style("matplotlib").line_width == 1.0
        assert lines.resolved_style("pyvista").line_width == 10.0  # the preset
        lines.config.style.line_width = 3.0
        # a neutral value on the block beats the override of its parent
        assert lines.resolved_style("matplotlib").line_width == 3.0

        mesh["A"].config.style.edge_width = 0.5
        assert mesh["A"]["Solids"].resolved_style().edge_width == 0.5
        assert lines.resolved_style().line_width == 3.0

        mesh["A"].config.named_styles["print"] = Style(opacity=1.0)
        print_style = mesh["A"]["Solids"].resolved_style(name="print")
        assert print_style.opacity == 1.0
        assert print_style.color == "red"  # the rest from the default style

        mesh["A"].config.meta["axisvm"] = {"model": "bridge.axs", "domain_id": 12}
        assert mesh["A"]["Solids"].config.meta == {}

    def test_override_for_the_backend_beats_neutral_on_the_same_block(
        self, mesh: PolyData
    ):
        block = mesh["A", "Beams"]
        block.config.style.line_width = 2.0
        block.config.backend_styles["matplotlib"] = Style(line_width=0.5)
        assert block.resolved_style("matplotlib").line_width == 0.5
        assert block.resolved_style("pyvista").line_width == 2.0

    def test_presets_come_last(self, mesh: PolyData, session_presets):
        lines = mesh["A", "Beams"]
        assert lines.resolved_style("matplotlib").line_width == 1.5
        presets("matplotlib", dim=1).line_width = 0.8
        assert lines.resolved_style("matplotlib").line_width == 0.8
        mesh.config.style.line_width = 2.0
        assert lines.resolved_style("matplotlib").line_width == 2.0
        # a block without cells has no preset
        assert mesh["A"].resolved_style("pyvista").tube is False

    def test_backend_options_cascade_per_option(self, mesh: PolyData):
        mesh.config.style.backend_options["pyvista"] = {"specular": 0.5, "ambient": 0.1}
        mesh["A"].config.backend_styles["pyvista"] = Style(
            backend_options={"pyvista": {"specular": 1.0}}
        )
        resolved = mesh["A", "Solids"].resolved_style("pyvista")
        assert resolved.backend_options == {
            "pyvista": {"specular": 1.0, "ambient": 0.1}
        }

    def test_named_style_is_looked_up_first(self, mesh: PolyData):
        mesh.config.named_styles["print"] = Style(color="black")
        mesh["A"].config.style.color = "red"
        assert mesh["A", "Solids"].resolved_style(name="print").color == "black"
        assert mesh["A", "Solids"].resolved_style().color == "red"
        # a block without the named style is resolved as with the default style
        assert mesh["A", "Solids"].resolved_style(name="draft").color == "red"

    def test_resolved_style_is_new(self, mesh: PolyData):
        mesh.config.style.backend_options["pyvista"] = {"specular": 0.5}
        style = mesh["A"].resolved_style()
        style.color = "red"
        style.backend_options["pyvista"]["specular"] = 1.0
        assert mesh.config.style.backend_options == {"pyvista": {"specular": 0.5}}
        assert mesh.config.style.local_values() == {
            "backend_options": {"pyvista": {"specular": 0.5}}
        }

    def test_unknown_backend(self, mesh: PolyData):
        with pytest.raises(ValueError, match="no plotting backend 'plotly'"):
            mesh.resolved_style("plotly")
        # an override for a backend that isn't registered is kept and ignored
        mesh.config.backend_styles["svg"] = Style(color="green")
        assert mesh.resolved_style("pyvista").color is None

    def test_default_backend(self, mesh: PolyData):
        mesh.config.backend_styles["pyvista"] = Style(color="green")
        assert mesh.resolved_style().color == "green"

    def test_properties_of_a_subclass(self, mesh: PolyData):
        mesh["A", "Frame"] = BeamMesh(celldata=L2(topology=np.array([[0, 1]])))
        mesh["A"].config.style.color = "navy"
        frame = mesh["A", "Frame"]
        frame.config.style.show_section = True
        resolved = frame.resolved_style()
        assert isinstance(resolved, BeamStyle)
        assert (resolved.show_section, resolved.color) == (True, "navy")
        # a parent with the property of a subclass: a plain child ignores it
        frame.config.backend_styles["pyvista"] = BeamStyle(show_section=False)
        frame["child"] = LineData()
        assert not hasattr(frame["child"].resolved_style(), "show_section")


class TestPlotting:
    def test_named_style_must_exist(self, mesh: PolyData):
        pytest.importorskip("pyvista")
        with pytest.raises(KeyError, match="named style 'print'"):
            mesh.pvplot(style="print", return_plotter=True, off_screen=True)
        with pytest.raises(KeyError, match="representation of PyVista"):
            mesh.pvplot(style="wireframe", return_plotter=True, off_screen=True)
        mesh["A", "Beams"].config.named_styles["print"] = Style(color="black")
        mesh.pvplot(style="print", return_plotter=True, off_screen=True)
        mesh.plot(style="print", return_plotter=True, off_screen=True)
        mesh["A", "Beams"].pvplot(style="print", return_plotter=True, off_screen=True)

    def test_config_key_was_removed(self, mesh: PolyData):
        pytest.importorskip("pyvista")
        with pytest.raises(TypeError, match="`config_key` was removed in 4.0"):
            mesh.pvplot(config_key=("pv", "default"), return_plotter=True)

    def test_style_reaches_pyvista(self, mesh: PolyData, monkeypatch):
        pv = pytest.importorskip("pyvista")
        mesh["A"].config.style.color = "red"
        mesh["A", "Solids"].config.style.edge_width = 2.0
        mesh["A", "Solids"].config.style.edge_color = "white"
        mesh["A", "Solids"].config.style.point_size = 3.0
        mesh["A", "Solids"].config.style.cmap = "jet"
        mesh["A", "Beams"].config.style.backend_options["pyvista"] = {"label": "B"}
        mesh["A", "Beams"].config.style.line_width = 4.0
        calls = []
        monkeypatch.setattr(
            pv.Plotter, "add_mesh", lambda self, mesh, **kw: calls.append(kw)
        )
        mesh.pvplot(return_plotter=True, off_screen=True, opacity=0.7)
        solids, beams = calls
        assert solids["color"] == "red" and beams["color"] == "red"
        assert (solids["line_width"], solids["edge_color"]) == (2.0, "white")
        assert (solids["point_size"], solids["cmap"]) == (3.0, "jet")
        assert solids["show_edges"] is True and "show_edges" not in beams
        assert (beams["line_width"], beams["render_lines_as_tubes"]) == (4.0, True)
        assert beams["label"] == "B"
        assert solids["opacity"] == beams["opacity"] == 0.7

        calls.clear()
        mesh["A", "Beams"].config.style.visible = False
        mesh.pvplot(
            return_plotter=True,
            off_screen=True,
            show_edges=False,
            edge_color="black",
            cmap="viridis",
            show_scalar_bar=False,
        )
        (solids,) = calls
        assert (solids["show_edges"], solids["edge_color"]) == (False, "black")
        assert (solids["cmap"], solids["show_scalar_bar"]) == ("viridis", False)
