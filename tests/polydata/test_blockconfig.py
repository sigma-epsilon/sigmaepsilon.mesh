"""The models of the configuration of a block (P6.1, §3.6 of the proposal)."""

import json
from typing import Annotated

import pytest
from pydantic import Field, ValidationError

from sigmaepsilon.mesh import PolyData
from sigmaepsilon.mesh.data import Attrs, BlockConfig, Cascade, Style


class BeamStyle(Style):
    show_section: bool = False


class BeamConfig(BlockConfig):
    style: BeamStyle = Field(default_factory=BeamStyle)
    backend_styles: dict[str, BeamStyle] = Field(default_factory=dict)
    named_styles: dict[str, BeamStyle] = Field(default_factory=dict)


class TestLocalValues:
    def test_nothing_set(self):
        config = BlockConfig()
        assert config.local_values() == {}
        assert config.attrs.model_fields_set == set()

    def test_default_set_explicitly_is_set(self):
        style = Style(opacity=1.0)
        style.color = None
        assert style.local_values() == {"opacity": 1.0, "color": None}
        assert style.is_set("color")
        assert not style.is_set("cmap")

    def test_changes_in_place_count(self):
        config = BlockConfig()
        config.attrs.material = "steel"
        config.backend_styles["matplotlib"] = Style(line_width=1.0)
        config.style.backend_options["pyvista"] = {"specular": 0.5}
        config.meta["axisvm"] = {"domain_id": 12}
        assert config.local_values() == {
            "attrs": {"material": "steel"},
            "style": {"backend_options": {"pyvista": {"specular": 0.5}}},
            "backend_styles": {"matplotlib": {"line_width": 1.0}},
            "meta": {"axisvm": {"domain_id": 12}},
        }

    def test_unset(self):
        attrs = Attrs(material="steel", note="x")
        attrs.unset("material")
        attrs.unset("note")
        assert attrs.material is None
        assert attrs.local_values() == {}
        with pytest.raises(KeyError):
            attrs.unset("note")
        style = Style(backend_options={"pyvista": {"specular": 0.5}})
        style.unset("backend_options")
        assert style.backend_options == {}
        assert not style.is_set("backend_options")

    def test_round_trip_through_json(self):
        config = BeamConfig()
        config.attrs.material = None
        config.attrs.set("AxisVM id", 12)
        config.style.show_section = True
        config.named_styles["print"] = BeamStyle(opacity=1.0)
        config.meta["blender"] = {"object": "Cube", "tags": [1, None]}
        restored = BeamConfig.model_validate_json(json.dumps(config.local_values()))
        assert restored == config
        assert restored.local_values() == config.local_values()
        assert restored.attrs.is_set("material")
        assert isinstance(restored.named_styles["print"], BeamStyle)


class TestAttrs:
    def test_cascading_fields(self):
        assert Attrs.cascading() == frozenset({"material", "t", "A"})

        class FemAttrs(Attrs):
            quadrature: Annotated[str | None, Cascade()] = None
            label: str | None = None

        assert FemAttrs.cascading() == frozenset({"material", "t", "A", "quadrature"})

    def test_redeclared_name_raises(self):
        with pytest.raises(TypeError, match="already declared by Attrs"):

            class _(Attrs):
                material: str = "steel"

    def test_private_names_are_not_checked(self):
        class CachedAttrs(Attrs):
            _cache: dict = {}

        assert "_cache" not in CachedAttrs.model_fields

    def test_undeclared_keys_are_json(self):
        attrs = Attrs()
        attrs.load_case = {"name": "dead", "factor": 1.35, "tags": ["a", None]}
        assert attrs.load_case["factor"] == 1.35
        with pytest.raises(ValidationError):
            attrs.handle = object()
        with pytest.raises(ValidationError):
            attrs.pair = (1, 2)
        assert "handle" not in attrs.local_values()
        with pytest.raises(ValidationError):
            Attrs(handle=object())

    def test_declared_fields_are_validated(self):
        attrs = Attrs()
        attrs.t = 1  # safe cast
        assert attrs.t == 1.0
        with pytest.raises(ValidationError):
            attrs.t = "thick"

    def test_get_and_set(self):
        attrs = Attrs()
        attrs.set("AxisVM id", 12)
        attrs.set("material", "steel")
        assert attrs.get("AxisVM id") == 12
        assert attrs.get("material") == "steel"
        assert attrs.get("name") is None
        assert attrs.get("missing", "default") == "default"
        with pytest.raises(ValidationError):
            attrs.set("AxisVM id", object())


class TestStyle:
    def test_unknown_name_raises(self):
        with pytest.raises(ValidationError):
            Style().colour = "red"
        with pytest.raises(ValidationError):
            Style(colour="red")

    def test_values_are_validated(self):
        style = Style()
        with pytest.raises(ValidationError):
            style.opacity = "half"
        with pytest.raises(ValidationError):
            style.opacity = 1.5
        with pytest.raises(ValidationError):
            style.line_width = 0.0
        assert style.local_values() == {}

    def test_redeclared_name_raises(self):
        with pytest.raises(TypeError, match="already declared by Style"):

            class _(Style):
                tube: bool = True

    def test_redeclared_name_of_a_subclass_raises(self):
        with pytest.raises(TypeError, match="already declared by BeamStyle"):

            class _(BeamStyle):
                show_section: bool = True

    def test_a_subclass_adds_properties(self):
        style = BeamStyle(show_section=True, line_width=2.0)
        assert style.local_values() == {"show_section": True, "line_width": 2.0}


class TestBlockConfig:
    def test_unknown_part_raises(self):
        with pytest.raises(ValidationError):
            BlockConfig().atrs = Attrs()

    def test_parts_are_validated_on_assignment(self):
        config = BlockConfig()
        config.attrs = {"material": "steel"}
        assert isinstance(config.attrs, Attrs)
        with pytest.raises(ValidationError):
            config.style = {"colour": "red"}
        with pytest.raises(ValidationError):
            config.meta = {"axisvm": {"handle": object()}}

    def test_subclass_style(self):
        config = BeamConfig(backend_styles={"pyvista": {"show_section": True}})
        assert isinstance(config.style, BeamStyle)
        assert isinstance(config.backend_styles["pyvista"], BeamStyle)

    def test_subclass_must_declare_every_style_field(self):
        with pytest.raises(TypeError, match="backend_styles must be declared"):

            class _(BlockConfig):
                style: BeamStyle = Field(default_factory=BeamStyle)


class TestConfigClass:
    def test_default(self):
        assert PolyData.config_class is BlockConfig

    def test_must_be_a_block_config(self):
        with pytest.raises(TypeError, match="subclass of BlockConfig"):

            class _(PolyData):
                label = "BadConfigClassMesh"
                config_class = dict
