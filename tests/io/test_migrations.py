"""
Versioning and migrations of saved meshes (section 3.13 of
design/data-model-proposal.md): the load policy, chains of migrations of synthetic
owners, opaque fields and `upgrade`.
"""

import sys

import numpy as np
import pytest

from sigmaepsilon.mesh import PointData, PolyData
from sigmaepsilon.mesh.cells import Q4
from sigmaepsilon.mesh.data import registry
from sigmaepsilon.mesh.data.fields import FieldSpec
from sigmaepsilon.mesh.io import migration, upgrade
from sigmaepsilon.mesh.io import migrations as module
from sigmaepsilon.mesh.io.migrations import (
    MeshPackageVersionError,
    StoredBlock,
    array_keys,
    installed_version,
)

from .compare import assert_same_mesh

__schema_version__ = 3
PACKAGE = __name__


class Plate(Q4):
    label = "Test_MigrationPlate"

    class Schema:
        density = FieldSpec(kind="scalar", location="cell", dtype="float64")


class Points(PointData):
    class Schema:
        load = FieldSpec(kind="array", shape=(3,), dtype="float64")


class PlateMesh(PolyData):
    label = "Test_MigrationPlateMesh"
    pointdata_class = Points


def plate_mesh() -> PlateMesh:
    x = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    points = Points(x=x, load=np.ones((4, 3)))
    cells = Plate(topology=np.array([[0, 1, 2, 3]]), density=7.85)
    mesh = PlateMesh(points)
    mesh["plates"] = PolyData(celldata=cells)
    return mesh


def as_version(d: dict, version: int, rename: dict | None = None) -> dict:
    """A description as if it was saved with an older version of this package."""
    d["description"]["schema_versions"][PACKAGE] = version
    for entry in d["description"]["blocks"]:
        for data in (entry["point"], entry["cell"]):
            for field in [] if data is None else data["core"]:
                if field["owner"]["package"] == PACKAGE:
                    field["owner"]["version"] = version
                    field["name"] = (rename or {}).get(field["name"], field["name"])
    return d


@pytest.fixture(autouse=True)
def no_migrations(monkeypatch):
    """Every test registers its own migrations, and no entry point is read."""
    monkeypatch.setattr(module, "_migrations", {})
    monkeypatch.setitem(registry._state, "entry_points_loaded", True)


def test_matching_versions():
    mesh = plate_mesh()
    loaded = PolyData.from_dict(mesh.to_dict())
    assert_same_mesh(mesh, loaded)
    assert loaded.to_dict()["description"]["schema_versions"] == {
        "sigmaepsilon.mesh": 1,
        PACKAGE: 3,
    }


def test_a_chain_of_migrations():
    calls = []

    @migration(PACKAGE, from_version=1, to_version=2)
    def rename_rho(block: StoredBlock) -> StoredBlock:
        calls.append((1, block.path, block.version))
        if "rho" in block.fields:
            block.fields.rename("rho", "density")
        return block

    @migration(PACKAGE, from_version=2, to_version=3)
    def scale_load(block: StoredBlock) -> StoredBlock:
        calls.append((2, block.path, block.version))
        if "load" in block.point_fields:
            block.point_fields.set("load", 2 * block.point_fields["load"])
        return block

    d = as_version(plate_mesh().to_dict(), 1, rename={"density": "rho"})
    loaded = PolyData.from_dict(d)
    assert calls == [(1, [], 1), (1, ["plates"], 1), (2, [], 2), (2, ["plates"], 2)]
    assert np.allclose(loaded["plates"].celldata.density, 7.85)
    assert np.allclose(loaded.pointdata.load, 2.0)
    again = loaded.to_dict()["description"]
    assert again["schema_versions"][PACKAGE] == 3
    # the description given is left as it was
    assert d["description"]["schema_versions"][PACKAGE] == 1


def test_migrate_false_raises():
    d = as_version(plate_mesh().to_dict(), 2)
    with pytest.raises(MeshPackageVersionError, match="migrate=False"):
        PolyData.from_dict(d, migrate=False)


def test_a_missing_step_is_named(monkeypatch):
    @migration(PACKAGE, from_version=1, to_version=2)
    def first(block):  # pragma: no cover
        return block

    read = []
    monkeypatch.setitem(registry._state, "entry_points_loaded", False)
    monkeypatch.setattr(registry, "entry_points", lambda group: read.append(1) or [])
    d = as_version(plate_mesh().to_dict(), 1)
    with pytest.raises(MeshPackageVersionError, match="no migration .* from version 2"):
        PolyData.from_dict(d)
    assert read == [1]  # the entry points were read for the missing step


def test_migrations_of_entry_points(monkeypatch):
    def load():
        @migration(PACKAGE, from_version=2, to_version=3)
        def nothing(block):
            return block

    monkeypatch.setitem(registry._state, "entry_points_loaded", False)
    monkeypatch.setattr(
        registry,
        "entry_points",
        lambda group: [type("EP", (), {"name": "x", "value": "x", "load": staticmethod(load)})],
    )
    loaded = PolyData.from_dict(as_version(plate_mesh().to_dict(), 2))
    assert np.allclose(loaded["plates"].celldata.density, 7.85)


def test_a_migration_returns_its_block():
    @migration(PACKAGE, from_version=2, to_version=3)
    def wrong(block):
        return None

    with pytest.raises(TypeError, match="must return the block"):
        PolyData.from_dict(as_version(plate_mesh().to_dict(), 2))


def test_a_newer_file_keeps_the_fields_opaque():
    mesh = plate_mesh()
    d = as_version(mesh.to_dict(), 4)
    with pytest.warns(UserWarning, match="newer than the installed version 3"):
        loaded = PolyData.from_dict(d)
    assert type(loaded) is PlateMesh
    assert loaded["plates"].celldata.density is None
    assert loaded.pointdata.load is None
    # saved again unchanged
    again = loaded.to_dict()
    assert again["description"]["schema_versions"][PACKAGE] == 4
    cell = again["description"]["blocks"][1]["cell"]
    density = next(f for f in cell["core"] if f["name"] == "density")
    assert density["owner"]["version"] == 4
    assert np.allclose(again["arrays"][density["array"]], 7.85)
    with pytest.warns(UserWarning, match="newer"):
        assert_same_mesh(loaded, PolyData.from_dict(again))
    with pytest.raises(MeshPackageVersionError, match="update"):
        PolyData.from_dict(d, on_newer="error")
    # a field of the installed version next to the opaque ones can't be saved
    loaded["plates"].celldata.density = 1.0
    with pytest.raises(ValueError, match="schema versions 4 and 3 in one mesh"):
        loaded.to_dict()


def test_a_missing_package_keeps_the_fields_opaque():
    d = plate_mesh().to_dict()
    for name in ("schema_versions", "packages"):
        d["description"][name]["tests.io.not_installed"] = d["description"][name].pop(PACKAGE)
    for entry in d["description"]["blocks"]:
        for data in (entry["point"], entry["cell"]):
            for field in [] if data is None else data["core"]:
                if field["owner"]["package"] == PACKAGE:
                    field["owner"]["package"] = "tests.io.not_installed"
    with pytest.warns(UserWarning, match="'tests.io.not_installed'.*isn't installed"):
        loaded = PolyData.from_dict(d)
    assert loaded["plates"].celldata.density is None
    assert loaded.to_dict()["description"]["schema_versions"]["tests.io.not_installed"] == 3
    with pytest.raises(MeshPackageVersionError, match="isn't installed"):
        PolyData.from_dict(d, on_missing="error")


@pytest.mark.parametrize("version", [0, 2])
def test_the_fields_of_this_package_are_never_opaque(version, monkeypatch):
    d = plate_mesh().to_dict()
    monkeypatch.setattr(sys.modules["sigmaepsilon.mesh"], "__schema_version__", version)
    match = "newer" if version == 0 else "no migration"
    with pytest.raises(MeshPackageVersionError, match=match):
        PolyData.from_dict(d)


def test_the_options_are_checked():
    d = plate_mesh().to_dict()
    with pytest.raises(ValueError, match="on_newer"):
        PolyData.from_dict(d, on_newer="ignore")
    with pytest.raises(ValueError, match="on_missing"):
        PolyData.from_dict(d, on_missing="ignore")


class TestStoredFields:
    def migrate(self, function):
        migration(PACKAGE, from_version=2, to_version=3)(function)
        return PolyData.from_dict(as_version(plate_mesh().to_dict(), 2))

    def test_what_a_migration_sees(self):
        seen = {}

        def look(block):
            seen[tuple(block.path)] = (
                sorted(block.fields),
                sorted(block.point_fields),
                block.container,
                block.celltype,
                len(block.fields),
                repr(block),
            )
            return block

        self.migrate(look)
        assert seen[()][:4] == ([], ["load"], ["Test_MigrationPlateMesh", "PolyData"], None)
        assert seen[("plates",)][0] == ["density"]  # not connectivity, of another owner
        assert seen[("plates",)][3][0] == "Test_MigrationPlate"
        assert seen[("plates",)][4] == 1
        assert seen[()][5] == f"StoredBlock(package={PACKAGE!r}, version=2, path=[])"

    def test_spec_and_config(self):
        def change(block):
            if block.celltype is not None:
                assert block.fields.spec("density")["dtype"] == "float64"
                block.config["attrs"] = {"material": "migrated"}
            return block

        loaded = self.migrate(change)
        assert loaded["plates"].config.attrs.material == "migrated"

    def test_remove_and_add(self):
        def change(block):
            if block.celltype is not None:
                block.fields.remove("density")
                block.fields.set(
                    "density", np.array([1.0]), spec=FieldSpec(kind="scalar", location="cell", dtype="float64", shape=())
                )
            return block

        loaded = self.migrate(change)
        assert np.allclose(loaded["plates"].celldata.density, 1.0)

    def test_set_with_a_dict_spec(self):
        def change(block):
            if block.celltype is not None:
                spec = block.fields.spec("density")
                block.fields.set("density", np.array([2.0]), spec=spec)
            return block

        assert np.allclose(self.migrate(change)["plates"].celldata.density, 2.0)

    @pytest.mark.parametrize(
        "change, error, match",
        [
            (lambda b: b.fields.rename("density", "connectivity"), ValueError, "already"),
            (lambda b: b.fields.rename("nothing", "x"), KeyError, "no stored field"),
            (lambda b: b.fields.set("new", np.zeros(1)), ValueError, "needs a spec"),
            (lambda b: b.fields.remove("connectivity"), KeyError, "no stored field"),
        ],
    )
    def test_errors(self, change, error, match):
        def apply(block):
            if block.celltype is not None:
                change(block)
            return block

        with pytest.raises(error, match=match):
            self.migrate(apply)

    def test_no_cells_to_set_a_field_in(self):
        def apply(block):
            if block.celltype is None:
                block.fields.set("x", np.zeros(1), spec={"kind": "scalar"})
            return block

        with pytest.raises(KeyError, match="no stored data"):
            self.migrate(apply)


class TestRegistration:
    def test_only_forward(self):
        with pytest.raises(ValueError, match="only go forward"):
            migration(PACKAGE, from_version=2, to_version=2)

    def test_versions_are_integers(self):
        with pytest.raises(TypeError, match="integers"):
            migration(PACKAGE, from_version="1", to_version=2)

    def test_one_migration_from_a_version(self):
        @migration(PACKAGE, from_version=1, to_version=2)
        def first(block):  # pragma: no cover
            return block

        def other(block):  # pragma: no cover
            return block

        with pytest.raises(ValueError, match="from schema version 1 already"):
            migration(PACKAGE, from_version=1, to_version=3)(other)
        # defining the same function again replaces it, e.g. in a notebook
        migration(PACKAGE, from_version=1, to_version=2)(first)
        assert module.migrations(PACKAGE)[1] == (2, first)


def test_installed_version(monkeypatch):
    assert installed_version("sigmaepsilon.mesh") == 1
    assert installed_version("tests.io.not_installed") is None
    monkeypatch.setattr(sys.modules[__name__], "__schema_version__", True)
    assert installed_version(PACKAGE) is None


@pytest.mark.parametrize("suffix", [".npz", ".h5"])
def test_upgrade(tmp_path, suffix):
    pytest.importorskip("h5py")

    @migration(PACKAGE, from_version=2, to_version=3)
    def rename(block):
        if "rho" in block.fields:
            block.fields.rename("rho", "density")
        return block

    path = tmp_path / f"model{suffix}"
    d = as_version(plate_mesh().to_dict(), 2, rename={"density": "rho"})
    from sigmaepsilon.mesh.io.backends import backend_for

    backend_for(path).write(path, d)
    with pytest.raises(MeshPackageVersionError):
        PolyData.load(path, migrate=False)
    upgrade(path)
    loaded = PolyData.load(path, migrate=False)
    assert np.allclose(loaded["plates"].celldata.density, 7.85)
    assert_same_mesh(plate_mesh(), loaded)
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]


def test_array_keys_cover_every_array():
    d = plate_mesh().to_dict()
    assert sorted(array_keys(d["description"])) == sorted(d["arrays"])
