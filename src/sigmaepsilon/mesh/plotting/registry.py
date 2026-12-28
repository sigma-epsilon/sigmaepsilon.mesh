"""
The registries of plotting: backends, renderers and presets.

- A **backend** (``"pyvista"``, ``"matplotlib"``) is registered with a name and
  whether it is available. One plot call uses one backend for the whole subtree.
- A **renderer** draws one block inside a backend. Renderers are registered per
  backend, either for a cell type, by its label, or for the cells of a topological
  dimension.
- A **preset** is a partial :class:`~sigmaepsilon.mesh.data.blockconfig.Style` with the
  defaults of one backend for one kind of cells, keyed like the renderers. Presets are
  settings of the session: changed in place, they apply to every mesh plotted
  afterwards, and they are never saved with a mesh.

For a cell type, the most specific entry wins: the label of the cell type, then the
labels of its bases (its ``base_label`` chain), then its topological dimension. For
presets the lookup is per property, so a preset of a cell type only needs to hold what
differs from the preset of its dimension.

Packages register their renderers and presets in a module named by an entry point of
the group ``sigmaepsilon.mesh.renderers``. The modules are imported at the first
lookup, so importing the library imports no other package.

>>> from sigmaepsilon.mesh.cells import L2, Q4
>>> from sigmaepsilon.mesh.plotting.registry import preset_values
>>> preset_values("pyvista", L2)
{'color': 'k', 'line_width': 10.0, 'tube': True}
>>> preset_values("pyvista", Q4)
{}
"""

import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import entry_points
from types import NoneType
from typing import Any, Callable, TypeVar

from ..config import __haspyvista__, __hasmatplotlib__
from ..data.blockconfig import Style

__all__ = [
    "ENTRY_POINT_GROUP",
    "Backend",
    "Renderer",
    "register_backend",
    "backends",
    "get_backend",
    "default_backend",
    "choose_backend",
    "unsupported_blocks",
    "blocks_to_draw",
    "register_renderer",
    "find_renderer",
    "register_preset",
    "presets",
    "preset_values",
    "lookup_keys",
]

ENTRY_POINT_GROUP = "sigmaepsilon.mesh.renderers"

# the modules of the library that register renderers and presets
_BUILTIN_MODULES = ("sigmaepsilon.mesh.plotting.renderers",)

Key = tuple[str, str | int]  # ("celltype", label) or ("dim", dimension)
R = TypeVar("R", bound=type)


@dataclass(frozen=True)
class Backend:
    """
    A plotting backend.

    Parameters
    ----------
    name: str
        The name the plot calls use, e.g. ``"pyvista"``.
    available: bool
        Whether the backend can be used, that is, whether its library is installed.
    install: str
        What to install to make the backend available, used in error messages.
    driver: str, Optional
        The function that plots a mesh with the backend, as ``"module:function"``.
        It is called with the mesh and the keyword arguments of the plot call.
    """

    name: str
    available: bool
    install: str
    driver: str | NoneType = None

    def plot(self, obj: Any, **kwargs) -> Any:
        """Plots a mesh with the backend, through its driver."""
        if self.driver is None:
            raise NotImplementedError(f"The backend {self.name!r} has no driver.")
        module, name = self.driver.split(":")
        return getattr(import_module(module), name)(obj, **kwargs)


class Renderer(ABC):
    """
    Draws the cells of one block with one backend.

    A renderer translates the resolved style of the block into the keyword arguments
    of its backend. It uses the properties of the elements it draws and ignores the
    others. The keyword arguments of the plot call are passed last, after the
    translated style and the backend options of the style.
    """

    @abstractmethod
    def render(self, block: Any, style: Style, figure: Any, **kwargs) -> Any:
        """Draws `block` with `style` on `figure`."""


_backends: dict[str, Backend] = {}
_renderers: dict[str, dict[Key, type[Renderer]]] = {}
_presets: dict[str, dict[Key, Style]] = {}
_state = {"plugins_loaded": False}


def register_backend(
    name: str, *, available: bool, install: str, driver: str | NoneType = None
) -> Backend:
    """
    Registers a backend, or replaces the one registered with the same name.

    Example
    -------
    >>> from sigmaepsilon.mesh.plotting.registry import backends
    >>> sorted(backends())
    ['matplotlib', 'pyvista']
    """
    backend = Backend(name=name, available=available, install=install, driver=driver)
    _backends[name] = backend
    _renderers.setdefault(name, {})
    _presets.setdefault(name, {})
    return backend


def backends() -> dict[str, Backend]:
    """Returns the registered backends by name."""
    return dict(_backends)


def get_backend(name: str) -> Backend:
    """
    Returns the backend registered as `name`, or raises a ``ValueError``.

    Example
    -------
    >>> from sigmaepsilon.mesh.plotting.registry import get_backend
    >>> get_backend("pyvista").install
    'pyvista'
    >>> get_backend("k3d")
    Traceback (most recent call last):
    ...
    ValueError: There is no plotting backend 'k3d'; the backends are 'matplotlib', 'pyvista'.
    """
    try:
        return _backends[name]
    except KeyError:
        known = ", ".join(repr(n) for n in sorted(_backends))
        raise ValueError(
            f"There is no plotting backend {name!r}; the backends are {known}."
        ) from None


def default_backend() -> str:
    """
    Returns the backend a plot uses if none is named: PyVista, or matplotlib if
    PyVista isn't installed.

    Example
    -------
    >>> from sigmaepsilon.mesh.plotting.registry import default_backend
    >>> default_backend()
    'pyvista'
    """
    return "pyvista" if _backends["pyvista"].available else "matplotlib"


def unsupported_blocks(obj: Any, backend: str) -> list:
    """
    Returns the blocks with cells of a mesh that a backend has no renderer for.

    Example
    -------
    >>> from sigmaepsilon.mesh import PolyData, PointData
    >>> from sigmaepsilon.mesh.cells import H8
    >>> from sigmaepsilon.mesh.grid import grid
    >>> from sigmaepsilon.mesh.plotting.registry import unsupported_blocks
    >>> coords, topo = grid(size=(1, 1, 1), shape=(1, 1, 1), eshape="H8")
    >>> mesh = PolyData(PointData(x=coords), H8(topology=topo))
    >>> len(unsupported_blocks(mesh, "matplotlib")), len(unsupported_blocks(mesh, "pyvista"))
    (1, 0)
    """
    return [
        block
        for block in obj.cellblocks(inclusive=True, deep=True)
        if find_renderer(backend, type(block.celldata)) is None
    ]


def blocks_to_draw(obj: Any, backend: str, skip_unsupported: bool = False) -> list:
    """
    Returns the blocks with cells of a mesh that a backend draws. If the backend
    can't draw some of them, it raises a ``ValueError`` naming them, unless
    `skip_unsupported` is ``True``.
    """
    unsupported = unsupported_blocks(obj, backend)
    if unsupported and not skip_unsupported:
        names = ", ".join(
            f"{list(block.address)} ({block.celldata.label})" for block in unsupported
        )
        raise ValueError(
            f"The {backend} backend can't draw the cells of the blocks {names}. Plot "
            "with another backend, or pass `skip_unsupported=True` to draw the rest."
        )
    skipped = {id(block) for block in unsupported}
    return [
        block
        for block in obj.cellblocks(inclusive=True, deep=True)
        if id(block) not in skipped
    ]


def choose_backend(obj: Any, backend: str | NoneType = None) -> Backend:
    """
    Returns the backend to plot a mesh with.

    A backend named explicitly is used as is, if it is available. Without a name,
    PyVista is used; if PyVista isn't installed, matplotlib is used with a warning
    if it can draw every block of the mesh, otherwise it raises an ``ImportError``.

    Example
    -------
    >>> from sigmaepsilon.mesh import PolyData
    >>> from sigmaepsilon.mesh.plotting.registry import choose_backend
    >>> choose_backend(PolyData()).name
    'pyvista'
    >>> choose_backend(PolyData(), "matplotlib").name
    'matplotlib'
    """
    if backend is not None:
        chosen = get_backend(backend)
        if not chosen.available:
            raise ImportError(
                f"Plotting with {chosen.name} needs {chosen.install}. Install it with "
                f"'pip install {chosen.install}'."
            )
        return chosen
    pyvista = _backends["pyvista"]
    if pyvista.available:
        return pyvista
    matplotlib = _backends["matplotlib"]
    if matplotlib.available and not unsupported_blocks(obj, "matplotlib"):
        warnings.warn(
            "PyVista isn't installed, so the mesh is plotted with matplotlib. Install "
            "PyVista with 'pip install pyvista' to plot with the default backend, or "
            'pass `backend="matplotlib"` to keep this one without a warning.',
            UserWarning,
            stacklevel=3,
        )
        return matplotlib
    raise ImportError(
        f"Plotting the mesh needs {pyvista.install}. Install it with "
        f"'pip install {pyvista.install}'."
    )


def _key(celltype: str | NoneType, dim: int | NoneType) -> Key:
    if (celltype is None) == (dim is None):
        raise TypeError("Give either the label of a cell type or a dimension.")
    if celltype is not None:
        if not isinstance(celltype, str):
            raise TypeError(
                f"The cell type is given by its label, a str, not {celltype!r}."
            )
        return ("celltype", celltype)
    if dim not in (1, 2, 3):
        raise ValueError(f"The dimension of cells is 1, 2 or 3, not {dim!r}.")
    return ("dim", dim)


def lookup_keys(celltype: type | Any) -> list[Key]:
    """
    Returns the keys of the registries for a cell type, from the most specific to the
    least specific: its label, the labels of its bases, its topological dimension.

    `celltype` is a subclass of :class:`~sigmaepsilon.mesh.data.CellData` or an
    instance of one.

    Example
    -------
    >>> from sigmaepsilon.mesh.cells import L2
    >>> from sigmaepsilon.mesh.plotting.registry import lookup_keys
    >>> class Beam(L2):
    ...     label = "ExampleBeam"
    >>> lookup_keys(Beam)
    [('celltype', 'ExampleBeam'), ('celltype', 'L2'), ('dim', 1)]
    """
    cls = celltype if isinstance(celltype, type) else type(celltype)
    keys: list[Key] = []
    for base in cls.__mro__:
        label = base.__dict__.get("label")
        if isinstance(label, str) and ("celltype", label) not in keys:
            keys.append(("celltype", label))
    geometry = getattr(cls, "Geometry", None)
    dim = getattr(geometry, "number_of_spatial_dimensions", None)
    if dim in (1, 2, 3):
        keys.append(("dim", dim))
    return keys


def register_renderer(
    backend: str, *, celltype: str | NoneType = None, dim: int | NoneType = None
) -> Callable[[R], R]:
    """
    A class decorator that registers a renderer for a backend, either for a cell type,
    by its label, or for the cells of a dimension.

    A renderer can't take the place of another one. A class defined again, for
    instance by running a cell of a notebook for the second time, replaces the
    previous one.

    Example
    -------
    >>> from sigmaepsilon.mesh.plotting.registry import (
    ...     Renderer, register_renderer, find_renderer
    ... )
    >>> from sigmaepsilon.mesh.cells import L2
    >>> class Beam(L2):
    ...     label = "ExampleRenderedBeam"
    >>> @register_renderer("pyvista", celltype="ExampleRenderedBeam")
    ... class BeamRenderer(Renderer):
    ...     def render(self, block, style, figure, **kwargs):
    ...         pass
    >>> find_renderer("pyvista", Beam) is BeamRenderer
    True
    """
    get_backend(backend)
    key = _key(celltype, dim)

    def decorator(cls: R) -> R:
        if not (isinstance(cls, type) and issubclass(cls, Renderer)):
            raise TypeError(f"{cls!r} is not a subclass of Renderer.")
        other = _renderers[backend].get(key)
        if other is not None and (other.__module__, other.__qualname__) != (
            cls.__module__,
            cls.__qualname__,
        ):
            raise ValueError(
                f"The {backend} renderer for {key[0]} {key[1]!r} is "
                f"{other.__module__}.{other.__qualname__} already."
            )
        _renderers[backend][key] = cls
        return cls

    return decorator


def find_renderer(backend: str, celltype: type | Any) -> type[Renderer] | NoneType:
    """
    Returns the renderer of a backend for a cell type, the most specific one, or
    ``None`` if the backend can't draw the cell type.
    """
    _load_plugins()
    get_backend(backend)
    renderers = _renderers[backend]
    for key in lookup_keys(celltype):
        if key in renderers:
            return renderers[key]
    return None


def register_preset(
    backend: str,
    *,
    celltype: str | NoneType = None,
    dim: int | NoneType = None,
    style: Style,
) -> Style:
    """
    Registers the preset of a backend for a cell type, by its label, or for the cells
    of a dimension, replacing the one registered before. Returns the preset, which
    is a copy of `style`.

    Example
    -------
    >>> from sigmaepsilon.mesh.data import Style
    >>> from sigmaepsilon.mesh.plotting.registry import register_preset
    >>> preset = register_preset(
    ...     "pyvista", celltype="ExamplePresetBeam", style=Style(color="navy")
    ... )
    >>> preset.local_values()
    {'color': 'navy'}
    """
    get_backend(backend)
    if not isinstance(style, Style):
        raise TypeError(f"A preset is a Style, not {style!r}.")
    preset = style.model_copy(deep=True)
    _presets[backend][_key(celltype, dim)] = preset
    return preset


def presets(
    backend: str, *, celltype: str | NoneType = None, dim: int | NoneType = None
) -> Style:
    """
    Returns the preset of a backend for a cell type or for a dimension, to read or to
    change in place for the rest of the session. A preset that doesn't exist yet is
    created empty.

    Example
    -------
    >>> from sigmaepsilon.mesh.cells import L2
    >>> from sigmaepsilon.mesh.plotting.registry import presets, preset_values
    >>> presets("matplotlib", dim=1).line_width = 0.8
    >>> preset_values("matplotlib", L2)["line_width"]
    0.8
    >>> presets("matplotlib", dim=1).line_width = 1.5
    """
    _load_plugins()
    get_backend(backend)
    return _presets[backend].setdefault(_key(celltype, dim), Style())


def preset_values(backend: str, celltype: type | Any) -> dict[str, Any]:
    """
    Returns the values the presets of a backend set for a cell type, each from the
    most specific preset that sets it. The backend options are merged per option.
    """
    _load_plugins()
    get_backend(backend)
    stored = _presets[backend]
    result: dict[str, Any] = {}
    options: dict[str, dict[str, Any]] = {}
    for key in lookup_keys(celltype):
        if key not in stored:
            continue
        for name, value in stored[key].local_values().items():
            if name == "backend_options":
                for target, values in value.items():
                    merged = options.setdefault(target, {})
                    for option, v in values.items():
                        merged.setdefault(option, v)
            else:
                result.setdefault(name, value)
    if options:
        result["backend_options"] = options
    return result


def _load_plugins() -> NoneType:
    """
    Imports the modules of the library that register renderers and presets, then the
    modules named by the entry points of the group :data:`ENTRY_POINT_GROUP`. Runs
    once per session. A module that fails to load gives a warning.
    """
    if _state["plugins_loaded"]:
        return
    _state["plugins_loaded"] = True
    for name in _BUILTIN_MODULES:
        import_module(name)
    for entry_point in entry_points(group=ENTRY_POINT_GROUP):
        try:
            entry_point.load()
        except Exception as e:  # pylint: disable=broad-exception-caught
            warnings.warn(
                f"The renderers of the entry point {entry_point.name!r} "
                f"({entry_point.value}) couldn't be loaded: {e!r}",
                RuntimeWarning,
                stacklevel=3,
            )


register_backend(
    "pyvista",
    available=__haspyvista__,
    install="pyvista",
    driver="sigmaepsilon.mesh.plotting.pvplot:pvplot",
)
register_backend(
    "matplotlib",
    available=__hasmatplotlib__,
    install="matplotlib",
    driver="sigmaepsilon.mesh.plotting.mplplot:mplplot",
)
