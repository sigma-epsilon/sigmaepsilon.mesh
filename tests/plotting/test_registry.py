"""The registries of plotting backends, renderers and presets (P6.4, §3.10)."""

import warnings
from copy import deepcopy
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from sigmaepsilon.mesh.cells import H8, L2, L3, Q4
from sigmaepsilon.mesh.data import Style
from sigmaepsilon.mesh.plotting import registry
from sigmaepsilon.mesh.plotting.registry import (
    ENTRY_POINT_GROUP,
    Renderer,
    backends,
    find_renderer,
    get_backend,
    lookup_keys,
    preset_values,
    presets,
    register_backend,
    register_preset,
    register_renderer,
)
from sigmaepsilon.mesh.plotting.renderers import register_presets


@pytest.fixture(autouse=True)
def session_registries(monkeypatch):
    """Every test works on copies of the registries of the session."""
    registry._load_plugins()
    monkeypatch.setattr(registry, "_backends", dict(registry._backends))
    monkeypatch.setattr(registry, "_renderers", deepcopy(registry._renderers))
    monkeypatch.setattr(registry, "_presets", deepcopy(registry._presets))


class Beam(L2):
    label = "RegistryTestBeam"


class Rod(Beam):
    label = "RegistryTestRod"


class Unlabelled(Beam):
    pass


def renderer(name: str) -> type[Renderer]:
    def render(self, block, style, figure, **kwargs):
        return name

    return type(name, (Renderer,), {"render": render})


class TestBackends:
    def test_builtin(self):
        assert set(backends()) == {"pyvista", "matplotlib"}
        assert get_backend("pyvista").available
        assert get_backend("matplotlib").install == "matplotlib"

    def test_unknown(self):
        with pytest.raises(ValueError, match="no plotting backend 'plotly'"):
            get_backend("plotly")
        with pytest.raises(ValueError):
            register_preset("plotly", dim=1, style=Style())

    def test_register(self):
        backend = register_backend("svg", available=False, install="svgwrite")
        assert get_backend("svg") is backend
        assert not backend.available
        assert find_renderer("svg", L2) is None
        assert preset_values("svg", L2) == {}


class TestLookupKeys:
    def test_label_chain_then_dimension(self):
        assert lookup_keys(Rod) == [
            ("celltype", "RegistryTestRod"),
            ("celltype", "RegistryTestBeam"),
            ("celltype", "L2"),
            ("dim", 1),
        ]

    def test_class_without_label(self):
        assert lookup_keys(Unlabelled) == lookup_keys(Beam)

    def test_instance(self):
        assert lookup_keys(Q4(topology=[[0, 1, 2, 3]])) == [
            ("celltype", "Q4"),
            ("dim", 2),
        ]

    def test_no_geometry(self):
        assert lookup_keys(object) == []


class TestRenderers:
    def test_most_specific_wins(self):
        register_backend("svg", available=True, install="svgwrite")
        lines = register_renderer("svg", dim=1)(renderer("Lines"))
        beams = register_renderer("svg", celltype="RegistryTestBeam")(
            renderer("Beams")
        )
        assert find_renderer("svg", L3) is lines
        assert find_renderer("svg", Beam) is beams
        assert find_renderer("svg", Rod) is beams
        assert find_renderer("svg", H8) is None

    def test_builtin(self):
        from sigmaepsilon.mesh.plotting.renderers import (
            MatplotlibLines,
            MatplotlibSurfaces,
            PyVistaCells,
        )

        assert find_renderer("pyvista", H8) is PyVistaCells
        assert find_renderer("pyvista", Rod) is PyVistaCells
        assert find_renderer("matplotlib", L3) is MatplotlibLines
        assert find_renderer("matplotlib", Q4) is MatplotlibSurfaces
        assert find_renderer("matplotlib", H8) is None

    def test_another_renderer_raises(self):
        register_renderer("pyvista", celltype="RegistryTestRod")(renderer("A"))
        with pytest.raises(ValueError, match="already"):
            register_renderer("pyvista", celltype="RegistryTestRod")(renderer("B"))

    def test_same_class_again_replaces(self):
        first = register_renderer("pyvista", celltype="RegistryTestRod")(
            renderer("Again")
        )
        second = register_renderer("pyvista", celltype="RegistryTestRod")(
            renderer("Again")
        )
        assert first is not second
        assert find_renderer("pyvista", Rod) is second

    def test_not_a_renderer(self):
        with pytest.raises(TypeError, match="not a subclass of Renderer"):
            register_renderer("pyvista", dim=2)(dict)

    def test_renderer_is_abstract(self):
        with pytest.raises(TypeError):
            Renderer()

    @pytest.mark.parametrize(
        "kwargs, error",
        [
            ({}, TypeError),
            ({"celltype": "L2", "dim": 1}, TypeError),
            ({"celltype": L2}, TypeError),
            ({"dim": 4}, ValueError),
        ],
    )
    def test_bad_keys(self, kwargs, error):
        with pytest.raises(error):
            register_renderer("pyvista", **kwargs)


class TestPresets:
    def test_builtin(self):
        assert preset_values("pyvista", L2) == {
            "color": "k",
            "line_width": 10.0,
            "tube": True,
        }
        assert preset_values("matplotlib", L3) == {"color": "k", "line_width": 1.5}
        assert preset_values("pyvista", H8) == {}

    def test_per_property(self):
        register_preset(
            "pyvista", celltype="RegistryTestBeam", style=Style(color="navy")
        )
        assert preset_values("pyvista", Rod) == {
            "color": "navy",
            "line_width": 10.0,
            "tube": True,
        }

    def test_backend_options_merge_per_option(self):
        register_preset(
            "pyvista",
            dim=1,
            style=Style(backend_options={"pyvista": {"specular": 0.5, "ambient": 0.1}}),
        )
        register_preset(
            "pyvista",
            celltype="RegistryTestBeam",
            style=Style(backend_options={"pyvista": {"specular": 1.0}}),
        )
        assert preset_values("pyvista", Beam)["backend_options"] == {
            "pyvista": {"specular": 1.0, "ambient": 0.1}
        }

    def test_changed_in_place(self):
        presets("matplotlib", dim=1).line_width = 0.8
        assert preset_values("matplotlib", L2)["line_width"] == 0.8
        with pytest.raises(ValidationError):
            presets("matplotlib", dim=1).line_width = -1.0

    def test_created_empty(self):
        preset = presets("matplotlib", celltype="RegistryTestRod")
        assert preset.local_values() == {}
        preset.color = "red"
        assert preset_values("matplotlib", Rod)["color"] == "red"
        assert presets("matplotlib", celltype="RegistryTestRod") is preset

    def test_registered_as_a_copy(self):
        style = Style(color="red")
        preset = register_preset("matplotlib", dim=2, style=style)
        style.color = "blue"
        assert preset.color == "red"

    def test_not_a_style(self):
        with pytest.raises(TypeError, match="is a Style"):
            register_preset("matplotlib", dim=2, style={"color": "red"})

    def test_restore_builtin(self):
        presets("pyvista", dim=1).tube = False
        register_presets()
        assert preset_values("pyvista", L2)["tube"] is True


class TestEntryPoints:
    def entry_point(self, load):
        return SimpleNamespace(name="plugin", value="plugin.renderers", load=load)

    def test_loaded_once_at_first_lookup(self, monkeypatch):
        calls = []

        def load():
            calls.append(True)
            register_preset(
                "matplotlib", celltype="RegistryTestRod", style=Style(color="green")
            )

        def fake_entry_points(group):
            assert group == ENTRY_POINT_GROUP
            return [self.entry_point(load)]

        monkeypatch.setattr(registry, "entry_points", fake_entry_points)
        monkeypatch.setitem(registry._state, "plugins_loaded", False)
        assert preset_values("matplotlib", Rod)["color"] == "green"
        find_renderer("matplotlib", Rod)
        assert calls == [True]

    def test_failing_plugin_warns(self, monkeypatch):
        def load():
            raise ImportError("no module named plugin")

        monkeypatch.setattr(
            registry, "entry_points", lambda group: [self.entry_point(load)]
        )
        monkeypatch.setitem(registry._state, "plugins_loaded", False)
        with pytest.warns(RuntimeWarning, match="couldn't be loaded"):
            find_renderer("pyvista", L2)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            find_renderer("pyvista", L2)
