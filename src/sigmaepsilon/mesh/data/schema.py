"""
The schemas of the data classes: the core fields a class declares, merged along the
class hierarchy.

A data class declares only its own fields, as :class:`~.fields.FieldSpec` instances
in a nested class called ``Schema``. When the class is created, the metaclass
:class:`~.meta.DataMeta` replaces it with a subclass of :class:`Schema` that holds
the fields of the class and of all its bases, each with its owner:

>>> from sigmaepsilon.mesh.data.fields import FieldSpec
>>> from sigmaepsilon.mesh.data.meta import ABC_Data
>>> class Data(ABC_Data):
...     class Schema:
...         density = FieldSpec(kind="scalar", location="cell")
>>> list(Data.Schema.fields())
['density']
>>> Data.Schema.owner("density").cls is Data
True
"""

import importlib
import json
import sys
from dataclasses import dataclass
from typing import Any, ClassVar

from .fields import FieldSpec

__all__ = ["Schema", "FieldOwner", "merge_schemas", "find_package"]

SCHEMA_VERSION_ATTR = "__schema_version__"


@dataclass(frozen=True)
class FieldOwner:
    """
    The owner of a core field: the class that declares it, and the package of that
    class with its schema version.
    """

    cls: type
    package: str
    version: int

    def to_dict(self) -> dict:
        """The owner as stored in a saved file."""
        return {
            "class": f"{self.cls.__module__}.{self.cls.__qualname__}",
            "package": self.package,
            "version": self.version,
        }


class Schema:
    """
    The merged schema of a data class: the specs of its core fields and their owners.
    Every data class has one, as ``cls.Schema``.
    """

    _fields: ClassVar[dict[str, FieldSpec]] = {}
    _owners: ClassVar[dict[str, FieldOwner]] = {}

    def __init__(self) -> None:  # pragma: no cover
        raise TypeError("a schema is used through its class, it has no instances")

    @classmethod
    def fields(cls) -> dict[str, FieldSpec]:
        """The specs of the core fields, by name, the fields of the bases first."""
        return dict(cls._fields)

    @classmethod
    def spec(cls, name: str) -> FieldSpec:
        """The spec of a core field."""
        return cls._fields[name]

    @classmethod
    def owner(cls, name: str) -> FieldOwner:
        """The owner of a core field."""
        return cls._owners[name]

    @classmethod
    def to_dict(cls) -> dict:
        """The schema as stored in a saved file: the spec and the owner of each field."""
        return {
            name: {
                "spec": spec.model_dump(mode="json"),
                "owner": cls._owners[name].to_dict(),
            }
            for name, spec in cls._fields.items()
        }

    @classmethod
    def to_json(cls) -> str:
        """The schema as JSON, see :meth:`to_dict`."""
        return json.dumps(cls.to_dict())


def find_package(module: str) -> tuple[str, int]:
    """
    Returns the package that owns the fields declared in a module, and its schema
    version: the first module that defines ``__schema_version__``, walking up from
    `module` (``a.b.c``, then ``a.b``, then ``a``).

    Raises
    ------
    TypeError
        If no module defines a schema version.
    """
    parts = module.split(".")
    for i in range(len(parts), 0, -1):
        name = ".".join(parts[:i])
        mod = sys.modules.get(name)
        if mod is None:
            try:
                mod = importlib.import_module(name)
            except ImportError:
                continue
        version = getattr(mod, SCHEMA_VERSION_ATTR, None)
        if version is not None:
            if not isinstance(version, int) or isinstance(version, bool):
                raise TypeError(
                    f"{name}.{SCHEMA_VERSION_ATTR} must be an int, got {version!r}"
                )
            return name, version
    raise TypeError(
        f"the module {module!r} declares fields, but neither it nor a package above "
        f"it defines `{SCHEMA_VERSION_ATTR}`; add one to the root module of the "
        "package, e.g. `__schema_version__ = 1`"
    )


def _declared_specs(cls: type, declared: type | None) -> dict[str, FieldSpec]:
    if declared is None:
        return {}
    if not isinstance(declared, type):
        raise TypeError(f"{cls.__name__}.Schema must be a class")
    specs = {}
    for name, value in vars(declared).items():
        if name.startswith("__") and name.endswith("__"):
            continue
        if not isinstance(value, FieldSpec):
            raise TypeError(
                f"{cls.__name__}.Schema.{name} is not a FieldSpec; a schema declares "
                "fields only"
            )
        if name.startswith("_"):
            raise TypeError(
                f"{cls.__name__}.Schema.{name}: the names of fields can't start with "
                "an underscore"
            )
        specs[name] = value
    return specs


def merge_schemas(cls: type, declared: type | None) -> type[Schema]:
    """
    Returns the merged schema of a data class: the fields of the schemas of its bases
    and the fields `declared` in its own nested ``Schema``.

    Raises
    ------
    TypeError
        If a declared name is already a field of a base, two bases have different
        fields with the same name, or a declared name is an attribute of the class.
    """
    fields: dict[str, FieldSpec] = {}
    owners: dict[str, FieldOwner] = {}
    for base in cls.__bases__:
        schema = getattr(base, "Schema", None)
        if not (isinstance(schema, type) and issubclass(schema, Schema)):
            continue
        for name, spec in schema._fields.items():
            owner = schema._owners[name]
            if name in owners and owners[name].cls is not owner.cls:
                raise TypeError(
                    f"{cls.__name__} combines two fields called {name!r}, declared by "
                    f"{owners[name].cls.__name__} and {owner.cls.__name__}"
                )
            fields[name] = spec
            owners[name] = owner

    specs = _declared_specs(cls, declared)
    if specs:
        package, version = find_package(cls.__module__)
        owner = FieldOwner(cls=cls, package=package, version=version)
    for name, spec in specs.items():
        if name in owners:
            raise TypeError(
                f"{cls.__name__}.Schema.{name}: {name!r} is already declared by "
                f"{owners[name].cls.__name__}; a field can't be declared again, not "
                "even with another spec"
            )
        own_property = isinstance(cls.__dict__.get(name), property)
        if hasattr(cls, name) and not own_property:
            # a class can give a field it declares a property of its own
            raise TypeError(
                f"{cls.__name__}.Schema.{name}: the field would hide the attribute "
                f"{name!r} of {cls.__name__}"
            )
        fields[name] = spec
        owners[name] = owner

    namespace = {
        "_fields": fields,
        "_owners": owners,
        "__qualname__": f"{cls.__qualname__}.Schema",
        "__module__": cls.__module__,
        "__doc__": f"The merged schema of {cls.__name__}.",
    }
    return type("Schema", (Schema,), namespace)


def field_property(name: str, spec: FieldSpec) -> property:
    """
    Returns the property of a core field. Reading it is the same as
    ``self.core.get(name)``, assigning to it the same as ``self.core.set(name,
    value)``.
    """

    def fget(self) -> Any:
        return self.core.get(name)

    def fset(self, value: Any) -> None:
        self.core.set(name, value)

    kind = f"{spec.kind}, {spec.location}" if spec.location else spec.kind
    return property(fget, fset, doc=f"The core field {name!r} ({kind}).")
