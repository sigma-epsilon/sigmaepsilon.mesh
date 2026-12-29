"""
The configuration of a block: its attributes, its style and the metadata of other
tools.

Every block of a mesh has a configuration, an instance of the ``config_class`` of its
class (:class:`BlockConfig` for :class:`~sigmaepsilon.mesh.data.PolyData`). It has
three parts, which differ in who reads them and in how they cascade:

- ``attrs``, an :class:`Attrs`: model properties read by the library and by packages,
  like a material or the thickness of 2D cells. A field marked with :class:`Cascade`
  is inherited from the blocks above, the others are not. Undeclared keys are allowed,
  with JSON values, and never cascade.
- ``style``, a :class:`Style`: how the block looks, the same for every plotting
  backend. Every property cascades. Overrides per backend go to ``backend_styles``,
  alternative styles (e.g. for print) to ``named_styles``.
- ``meta``: annotations of other tools, namespaced by tool. The library never reads
  them, and they never cascade.

All models validate the values when they are set, and a configuration holds only the
values set on its block: a value that is not set is not the default value set
explicitly, even if both are the same (or both are ``None``). Only the values set are
saved, so a changed default reaches existing meshes.

>>> from sigmaepsilon.mesh.data.blockconfig import BlockConfig
>>> config = BlockConfig()
>>> config.attrs.material = "steel"
>>> config.style.opacity = 0.5
>>> config.local_values()
{'attrs': {'material': 'steel'}, 'style': {'opacity': 0.5}}
>>> config.style.opacity = "half"
Traceback (most recent call last):
...
pydantic_core._pydantic_core.ValidationError: 1 validation error for Style
opacity
  Input should be a valid number, unable to parse string as a number ...

Packages extend the configuration by subclassing the models. A subclass of
:class:`Attrs` or :class:`Style` adds new names and can't declare a name of its bases
again; the defaults of the plotting backends for a kind of cells are presets of the
plotting layer, not defaults of a style.
"""

import inspect
from dataclasses import dataclass
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, JsonValue
from pydantic.fields import FieldInfo

__all__ = ["Cascade", "Attrs", "Style", "BlockConfig"]


@dataclass(frozen=True)
class Cascade:
    """
    Marks a field of :class:`Attrs` that cascades: a block that doesn't set it takes
    the value of its parent, and so on up to the root. Use it as metadata of
    ``typing.Annotated``.

    Example
    -------
    >>> from typing import Annotated
    >>> from sigmaepsilon.mesh.data.blockconfig import Attrs, Cascade
    >>> class FemAttrs(Attrs):
    ...     quadrature: Annotated[str | None, Cascade()] = None
    >>> "quadrature" in FemAttrs.cascading()
    True
    """


def _model_fields(cls: type[BaseModel]) -> dict[str, FieldInfo]:
    """The fields of a model class, by name."""
    return dict(cls.model_fields)


class _LocalValues(BaseModel):
    """
    A model that knows which of its values were set. Nested models of this kind and
    dicts count as set when they hold anything, since they are usually changed in
    place (``config.attrs.material = ...``, ``config.meta["tool"] = {...}``).
    """

    model_config = ConfigDict(validate_assignment=True)

    def local_values(self) -> dict[str, Any]:
        """
        Returns the values set on the model, as a dict of JSON values that
        ``model_validate`` turns back into an equal model, with the same values set.
        """
        result: dict[str, Any] = {}
        for name in _model_fields(type(self)):
            value = getattr(self, name)
            is_set = name in self.model_fields_set
            if isinstance(value, _LocalValues):
                local = value.local_values()
                if local or is_set:
                    result[name] = local
            elif isinstance(value, dict):
                if value or is_set:
                    result[name] = {
                        k: v.local_values() if isinstance(v, _LocalValues) else v
                        for k, v in value.items()
                    }
            elif is_set:
                result[name] = value
        result.update(self.__pydantic_extra__ or {})
        return result

    def is_set(self, name: str) -> bool:
        """
        Returns ``True`` if a value was set under `name` on this model.

        Example
        -------
        >>> from sigmaepsilon.mesh.data.blockconfig import Style
        >>> style = Style(color=None)
        >>> style.is_set("color"), style.is_set("opacity")
        (True, False)
        """
        return name in self.local_values()

    def unset(self, name: str) -> None:
        """
        Removes the value set under `name`, so that the default applies again, or the
        value of the blocks above for a value that cascades.

        Example
        -------
        >>> from sigmaepsilon.mesh.data.blockconfig import Style
        >>> style = Style(opacity=0.5)
        >>> style.unset("opacity")
        >>> style.opacity, style.is_set("opacity")
        (1.0, False)
        """
        extra = self.__pydantic_extra__
        if extra is not None and name in extra:
            del extra[name]
        elif name in _model_fields(type(self)):
            field = _model_fields(type(self))[name]
            self.__dict__[name] = field.get_default(call_default_factory=True)
        else:
            raise KeyError(f"{type(self).__name__} has no value {name!r}")
        self.__pydantic_fields_set__.discard(name)

    @classmethod
    def _check_declared_once(cls) -> None:
        bases = [b for b in cls.__mro__[1:] if issubclass(b, _LocalValues)]
        for name in inspect.get_annotations(cls):
            if name.startswith("_"):
                continue
            for base in bases:
                if name in _model_fields(base):
                    raise TypeError(
                        f"{cls.__name__}.{name}: {name!r} is already declared by "
                        f"{base.__name__}; a subclass adds new names and can't "
                        "declare a name of its bases again"
                    )


class Attrs(_LocalValues):
    """
    The attributes of a block: model properties read by the library and by packages.

    A field marked with :class:`Cascade` is looked up on the block, then on its
    parent, and so on up to the root, then in its default. The other fields and the
    undeclared keys are taken from the block itself only. The values under undeclared
    keys must be JSON values; keys that aren't valid Python names are reached with
    :meth:`get` and :meth:`set`.

    Parameters
    ----------
    material: str, Optional
        The name of the material. It cascades.
    name: str, Optional
        The name of the block. It doesn't cascade.
    description: str, Optional
        Free text about the block. It doesn't cascade.
    t: float, Optional
        The thickness of 2D cells that don't have their own. It cascades.
    A: float, Optional
        The cross-sectional area of 1D cells that don't have their own. It cascades.

    Example
    -------
    >>> from sigmaepsilon.mesh.data.blockconfig import Attrs
    >>> attrs = Attrs(material="steel")
    >>> attrs.load_case = "dead"
    >>> attrs.set("AxisVM id", 12)
    >>> attrs.get("AxisVM id")
    12
    >>> sorted(attrs.cascading())
    ['A', 'material', 't']
    """

    model_config = ConfigDict(extra="allow")

    __pydantic_extra__: dict[str, JsonValue]

    material: Annotated[str | None, Cascade()] = None
    name: str | None = None
    description: str | None = None
    t: Annotated[float | None, Cascade()] = None
    A: Annotated[float | None, Cascade()] = None

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        cls._check_declared_once()

    @classmethod
    def cascading(cls) -> frozenset[str]:
        """Returns the names of the fields that cascade."""
        return frozenset(
            name
            for name, field in _model_fields(cls).items()
            if any(isinstance(m, Cascade) for m in field.metadata)
        )

    def get(self, key: str, default: Any = None) -> Any:
        """
        Returns the value under `key`, declared or not, or `default` if there is no
        such value.
        """
        if key in _model_fields(type(self)):
            return getattr(self, key)
        return (self.__pydantic_extra__ or {}).get(key, default)

    def set(self, key: str, value: Any) -> None:
        """
        Sets the value under `key`, declared or not. The value is validated like
        an assignment to an attribute.
        """
        setattr(self, key, value)


class Style(_LocalValues):
    """
    How a block looks, the same for every plotting backend. Every property cascades,
    and an unknown name raises.

    A renderer uses the properties of the elements it draws and ignores the others.
    The values that are ``None`` leave the choice to the renderer, or to the preset of
    the backend for the kind of cells.

    Parameters
    ----------
    color: str, Optional
        The colour of the cells: the line of a 1D cell, the surface of a 2D or 3D cell.
    opacity: float, Optional
        The opacity of the cells, between 0 and 1. Default is 1.
    visible: bool, Optional
        Whether the cells are drawn. Default is ``True``.
    cmap: str, Optional
        The colour map of the data drawn on the cells.
    show_edges: bool, Optional
        Whether the edges of the mesh are drawn over 2D and 3D cells. Default is
        ``True``.
    edge_color: str, Optional
        The colour of the edges of the mesh.
    edge_width: float, Optional
        The width of the edges of the mesh.
    line_width: float, Optional
        The width of 1D cells.
    tube: bool, Optional
        Whether 1D cells are drawn as tubes. Default is ``False``.
    point_size: float, Optional
        The size of the nodes.
    backend_options: dict, Optional
        Keyword arguments for one backend each, passed as they are, e.g.
        ``{"pyvista": {"specular": 0.5}}``.

    Example
    -------
    >>> from sigmaepsilon.mesh.data.blockconfig import Style
    >>> style = Style(color="red", line_width=2.0)
    >>> style.colour = "red"
    Traceback (most recent call last):
    ...
    pydantic_core._pydantic_core.ValidationError: 1 validation error for Style
    colour
      Object has no attribute 'colour' ...
    """

    model_config = ConfigDict(extra="forbid")

    color: str | None = None
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    visible: bool = True
    cmap: str | None = None
    show_edges: bool = True
    edge_color: str | None = None
    edge_width: float | None = Field(default=None, gt=0.0)
    line_width: float | None = Field(default=None, gt=0.0)
    tube: bool = False
    point_size: float | None = Field(default=None, gt=0.0)
    backend_options: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        cls._check_declared_once()

    @classmethod
    def properties(cls) -> frozenset[str]:
        """
        Returns the names of the properties of the style, all fields but the
        backend options.

        Example
        -------
        >>> from sigmaepsilon.mesh.data.blockconfig import Style
        >>> "line_width" in Style.properties(), "backend_options" in Style.properties()
        (True, False)
        """
        return frozenset(_model_fields(cls)) - {"backend_options"}


class BlockConfig(_LocalValues):
    """
    The configuration of a block: everything set on the block apart from its point
    and cell data.

    A package that adds style properties subclasses :class:`Style` and declares the
    subclass for ``style``, ``backend_styles`` and ``named_styles`` in a subclass of
    this model, which a block class names in its ``config_class``.

    Parameters
    ----------
    attrs: Attrs, Optional
        The attributes of the block.
    style: Style, Optional
        The style of the block, for every backend.
    backend_styles: dict, Optional
        Overrides of the style per backend, e.g.
        ``{"matplotlib": Style(line_width=1.0)}``.
    named_styles: dict, Optional
        Alternative styles by name, e.g. ``{"print": Style(opacity=1.0)}``.
    meta: dict, Optional
        Annotations of other tools, namespaced by tool, as JSON values. The library
        never reads them, and they never cascade.

    Example
    -------
    >>> from pydantic import Field
    >>> from sigmaepsilon.mesh.data.blockconfig import BlockConfig, Style
    >>> class BeamStyle(Style):
    ...     show_section: bool = False
    >>> class BeamConfig(BlockConfig):
    ...     style: BeamStyle = Field(default_factory=BeamStyle)
    ...     backend_styles: dict[str, BeamStyle] = Field(default_factory=dict)
    ...     named_styles: dict[str, BeamStyle] = Field(default_factory=dict)
    >>> config = BeamConfig()
    >>> config.style.show_section = True
    >>> config.meta["axisvm"] = {"domain_id": 12}
    >>> BeamConfig.model_validate(config.local_values()) == config
    True
    """

    model_config = ConfigDict(extra="forbid")

    attrs: Attrs = Field(default_factory=Attrs)
    style: Style = Field(default_factory=Style)
    backend_styles: dict[str, Style] = Field(default_factory=dict)
    named_styles: dict[str, Style] = Field(default_factory=dict)
    meta: dict[str, dict[str, JsonValue]] = Field(default_factory=dict)

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        style = _model_fields(cls)["style"].annotation
        for name in ("backend_styles", "named_styles"):
            annotation = _model_fields(cls)[name].annotation
            if annotation != dict[str, style]:
                raise TypeError(
                    f"{cls.__name__}.{name} must be declared as dict[str, "
                    f"{style.__name__}], like the style of the configuration"
                )
